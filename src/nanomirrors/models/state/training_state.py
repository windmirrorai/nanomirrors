from dataclasses import asdict, dataclass
from typing import Optional, List, Tuple, Dict
from datetime import timedelta
from tqdm import tqdm
from pathlib import Path
import logging
import time

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import anndata as ad
from huggingface_hub import hf_hub_download
from geomloss import SamplesLoss

from nanomirrors.data.perturbation_dataset import PairedSetPerturbationDataset
from nanomirrors.models.state.configuration_state import StateConfig
from nanomirrors.models.state.input_encoding_state import StateInputEncoderForPerturbation

from nanomirrors.evaluation.perturbation_eval import compute_perturbation_metrics, compute_single_perturbation_metric


@dataclass
class StateTrainerConfig:
    lr: float = 1e-3
    max_steps: int = 20000
    batch_size: int = 32
    amp: bool = False # Use automatic mixed precision during training

    gradient_clip_norm: float = 10.0
    early_stopping_patience: int = 10 # Number of validation steps with no improvement after which training will be stopped

    val_every: int = 100
    log_every: int = 20

class StateTrainerForPerturbationResponsePrediction:

    def __init__(self, 
                 model: nn.Module,
                 config: StateTrainerConfig,
                 device: torch.device,
                 logger: Optional[logging.Logger] = None,
                 save_dir: str = "./"):
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.logger = logger
        self.save_dir = save_dir

        self.cell_set_size = model.config.cell_set_size

        self.distributed = dist.is_initialized()
        self.rank = dist.get_rank() if self.distributed else 0
        self.world_size = dist.get_world_size() if self.distributed else 1
        self.is_main = self.rank == 0

        self.model.to(self.device)
        if self.distributed:
            device_ids = (
                [self.device.index if self.device.index is not None else torch.cuda.current_device()]
                if self.device.type == "cuda" else None
            )
            # Optional conditioning parameters (e.g., batch_encoder) may be unused.
            self.train_model = DDP(self.model, device_ids=device_ids, find_unused_parameters=False)
            self.cpu_group = dist.new_group(backend="gloo", timeout=timedelta(hours=6))
        else:
            self.train_model = self.model
            self.cpu_group = None

        # Initialize the input encoder.
        self.perturbation_features = None
        if not self.model.config.use_multi_hot:
            self.perturbation_feature_path = hf_hub_download(
                repo_id="windmirror/pretrained_embeddings",
                repo_type="dataset",
                filename="ESM2_pert_features.pt",
                revision="main",
            )
            self.perturbation_features = torch.load(
                self.perturbation_feature_path,
                map_location="cpu",
                weights_only=True,
            )
        self.train_input_encoder = StateInputEncoderForPerturbation(
            perturbation_features=self.perturbation_features,
            use_multi_hot=self.model.config.use_multi_hot,
            input_key="ctrl_embeddings" if self.model.config.embedding_key is not None else "ctrl_exprs",
            target_key="embeddings" if self.model.config.embedding_key is not None else "exprs",
            gene_target_key="exprs" if self.model.config.embedding_key is not None else None,
        )

        self.eval_input_encoder = self.train_input_encoder
        

        self.loss_fn = SamplesLoss(loss="energy")
        self.optimizer = torch.optim.Adam(self.model.parameters(), 
                                          lr=self.config.lr)
        self.amp = self.config.amp
        self.amp_dtype = (
            torch.bfloat16
            if self.device.type == "cpu"
            or (
                self.device.type == "cuda"
                and torch.cuda.is_bf16_supported()
            )
            else torch.float16
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(
                self.amp
                and self.device.type == "cuda"
                and self.amp_dtype == torch.float16
            ),
        ) # Only use scaler if AMP is enabled and using float16 on CUDA since bf16 does not require it

        self.global_step = 0

        self._log(f"Trainer initialized with device: {self.device}, amp: {self.amp}, amp_dtype: {self.amp_dtype}")

    def _log(self, message):
        if not self.is_main:
            return
        if self.logger:
            self.logger.info(message)
        else:
            print(message)

    def loss_func(self, outputs, targets, gene_targets=None):
        if self.model.config.output_space == "embedding":
            embedding_outputs, gene_outputs = outputs
            return (
                self.loss_fn(embedding_outputs, targets).mean(axis=0)
                + self.model.config.gene_loss_weight * self.loss_fn(gene_outputs, gene_targets).mean(axis=0)
            )
        else:
            loss = self.loss_fn(outputs, targets).mean(axis=0)
            return loss

    def train_step(self, batch, debug = False):
        if debug:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            if self.distributed:
                dist.barrier()
            start_time = time.perf_counter()

        self.train_model.train()
        self.optimizer.zero_grad()

        encoded_batch = self.train_input_encoder.encode(batch)
        encoded_batch = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in encoded_batch.items()
        }

        with torch.amp.autocast(
            device_type=self.device.type, 
            dtype=self.amp_dtype,
            enabled=self.amp):
            outputs = self.train_model(
                basal_exprs=encoded_batch["basal_exprs"],
                perts=encoded_batch["perts"],
                batch=encoded_batch.get("batch", None)
            )
            loss = self.loss_func(outputs, encoded_batch["targets"], encoded_batch.get("gene_targets"))

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)

        norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            self.config.gradient_clip_norm,
            error_if_nonfinite=False if self.scaler.is_enabled() else True,
        )
        if not torch.isfinite(norm):
            self._log(
                f"Found infinite gradient. This may be caused by the gradient "
                f"scaler. The current scale is {self.scaler.get_scale()}. This warning "
                "can be ignored if no longer occurs after autoscaling of the scaler."
            )

        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        self.global_step += 1

        if debug:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = torch.tensor(time.perf_counter() - start_time, dtype=torch.float32, device=self.device)
            if self.distributed:
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            global_batch_size = encoded_batch["basal_exprs"].size(0) * self.world_size
            self._log(f"Step {self.global_step} | Loss: {loss.item():.4f} | Scaler: {self.scaler.get_scale()} | Norm: {norm:.4f} | ET/Set: {elapsed.item() / global_batch_size:.4f}s")

        return loss.detach().item()

    @torch.no_grad
    def val_step(self, batch, debug = False):
        self.model.eval()

        encoded_batch = self.eval_input_encoder.encode(batch)
        encoded_batch = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in encoded_batch.items()
        }

        with torch.amp.autocast(
            device_type=self.device.type, 
            dtype=self.amp_dtype,
            enabled=self.amp):
            outputs = self.model(
                basal_exprs=encoded_batch["basal_exprs"],
                perts=encoded_batch["perts"],
                batch=encoded_batch.get("batch", None)
            )
            loss = self.loss_func(outputs, encoded_batch["targets"], encoded_batch.get("gene_targets"))

        if debug and self.is_main:
            print(f"\nValidation | Loss: {loss.item():.4f}\n")

        return loss.detach().item()
    
    @torch.inference_mode()
    def test_step(self, batch, debug: bool = False) -> Tuple[float, torch.Tensor, torch.Tensor, int]:
        self.model.eval()
    
        encoded_batch = self.eval_input_encoder.encode(batch)
        encoded_batch = {
            key: value.to(self.device) if isinstance(value, torch.Tensor) else value
            for key, value in encoded_batch.items()
        }
        with torch.amp.autocast(
            device_type=self.device.type, 
            dtype=self.amp_dtype,
            enabled=self.amp):
            outputs = self.model(
                basal_exprs=encoded_batch["basal_exprs"],
                perts=encoded_batch["perts"],
                batch=encoded_batch.get("batch", None)
            )
            loss = self.loss_func(outputs, encoded_batch["targets"], encoded_batch.get("gene_targets"))
        
        if debug and self.is_main:
            print(f"\nTest | Loss: {loss.item():.4f}\n")
        
        targets = encoded_batch["targets"]
        if self.model.config.output_space == "embedding":
            outputs = outputs[1] # decoded gene expression from embedding space.
            targets = encoded_batch["gene_targets"] # gt gene expressions.
        return loss.detach().item(), outputs, targets, outputs.size(0)

    def train(self, 
              train_data: ad.AnnData,
              val_data: Optional[ad.AnnData] = None,
              checkpoint_path: Optional[str] = None, 
              debug: bool = False):

        if "covariates" not in train_data.uns:
            raise ValueError("Covariates not found in  `train_data.uns['covariates']`. Please ensure that the training data contains covariates.")
        if val_data is not None and "covariates" not in val_data.uns:
            raise ValueError("Covariates not found in  `val_data.uns['covariates']`. Please ensure that the validation data contains covariates.")
        
        # Initialize datasets and dataloaders
        train_dataset = PairedSetPerturbationDataset(train_data, 
                                                      set_size=self.cell_set_size,
                                                      embedding_key=self.model.config.embedding_key,
                                                      include_ctrl_ctrl_pairs=True,
                                                      set_covariates=train_data.uns['covariates'])
        if len(train_dataset) == 0:
            raise ValueError("No cell sets available for training.")
        train_sampler = DistributedSampler(train_dataset, shuffle=True) if self.distributed else None
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size,
                                  sampler=train_sampler, shuffle=(train_sampler is None))

        if val_data is not None:
            val_dataset = PairedSetPerturbationDataset(val_data, 
                                                        set_size=self.cell_set_size,
                                                        embedding_key=self.model.config.embedding_key,
                                                        include_ctrl_ctrl_pairs=True,
                                                        set_covariates=val_data.uns['covariates'])
            val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size,
                                    sampler=range(self.rank, len(val_dataset), self.world_size), shuffle=False)
        else:
            val_loader = None
        
        train_losses = []
        val_losses = []
        metrics_history = []

        self.best_val_metric = float("-inf")
        metric_category= "expression"
        metric_name = "pearson_delta_all_genes"
        self.patience = 0

        stop_training = self.global_step >= self.config.max_steps
        pbar = tqdm(
            total=self.config.max_steps,
            initial=self.global_step,
            desc="Training",
            unit="step",
            disable=not self.is_main or debug,
        )
        epoch = 0
        while not stop_training:
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            for batch in train_loader:
                prev_global_step = self.global_step
                loss = self.train_step(batch, debug=debug)
                train_losses.append({"step": self.global_step, "train_loss": loss})

                pbar.update(self.global_step - prev_global_step)
                pbar.set_postfix(loss=f"{loss:.4f}")

                if self.global_step % self.config.log_every == 0 or self.global_step == 1:
                    self._log(f"Step {self.global_step}, Train Loss: {loss:.4f}")
    
                '''
                Perform validation every self.config.val_every steps.
                '''
                if self.global_step % self.config.val_every == 0 or self.global_step == 1:
                    if val_loader is None:
                        self._log("[Warning] Validation loader is not provided. No checkpoint will be saved.")
                    else:
                        val_loss, val_results, _, _, _, _ = self.evaluate(
                            loader=val_loader, debug=debug,
                            metric_category=metric_category, metric_name=metric_name)
                        val_losses.append({"step": self.global_step, "val_loss": val_loss})
                        metrics_history.append({"step": self.global_step, **val_results}) 

                        # Log the current step and validation results.
                        self._log(f"Step {self.global_step}")
                        for k, v in val_results.items():
                            self._log(f"{k}: {v}")

                        # Save best model based on the specified validation metric.
                        if val_results[metric_category][metric_name] > self.best_val_metric:
                            self.best_val_metric = val_results[metric_category][metric_name]
                            if checkpoint_path is not None:
                                self.save_checkpoint(checkpoint_path)
                                self._log(f"New best model saved with {metric_name}: {self.best_val_metric:.4f}")
                            self.patience = 0
                        else:
                            self.patience += 1
                            if self.patience >= self.config.early_stopping_patience:
                                self._log(f"Early stopping triggered after {self.global_step} steps.")
                                stop_training = True
                                break

                if self.global_step >= self.config.max_steps:
                    self._log(f"Maximum training steps reached: {self.global_step}, stopping training.")
                    stop_training = True
                    break
            epoch += 1
        pbar.close()
        
        return {
            "train_losses": train_losses,
            "val_losses": val_losses,
            "metrics_history": metrics_history
        }
    
    def evaluate(self, loader, debug=False, metric_category=None, metric_name=None):
        n_genes = loader.dataset.adata.n_vars

        if debug:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            if self.distributed:
                dist.barrier()
            start_time = time.perf_counter()

        # Synchronize buffers once before independent evaluation forwards.
        if self.distributed:
            for buffer in self.model.buffers():
                dist.broadcast(buffer, src=0)

        preds = [] #[n_cells, n_genes]
        gts = []
        perturbations = []
        covariates = {}
        loss_sum = 0.0
        loss_count = 0
        
        for batch in tqdm(loader, desc="Evaluating", disable=not self.is_main or debug):
            loss, outputs, targets, n_sets = self.test_step(batch, debug=debug)
            loss_sum += loss * n_sets
            loss_count += n_sets
            assert outputs.size(1) == self.cell_set_size, (
                f"Expected set size {self.cell_set_size}, got {outputs.size(1)}"
            )

            # Flatten the outputs and targets to have shape (n_cells * cell_set_size, n_genes)
            preds.append(outputs.detach().float().reshape(-1, n_genes).cpu().numpy())
            gts.append(targets.detach().float().reshape(-1, n_genes).cpu().numpy())
            perturbations.extend(p for p in batch["perturbations"] for _ in range(self.cell_set_size))
            for key, value in batch["covariates"].items():
                covariates.setdefault(key, []).extend(v for v in value for _ in range(self.cell_set_size))
                
        local_results = (
            preds, gts, perturbations, covariates, loss_sum, loss_count
        )

        if self.distributed:
            gathered = [None] * self.world_size if self.is_main else None
            dist.gather_object(
                local_results,
                object_gather_list=gathered,
                dst=0,
                group=self.cpu_group,
            )
        else:
            gathered = [local_results]

        summary = [None]

        if self.is_main:
            preds = np.concatenate([batch for result in gathered for batch in result[0]], axis=0)
            gts = np.concatenate([batch for result in gathered for batch in result[1]], axis=0)
            perturbations = [p for result in gathered for p in result[2]]

            covariates = {}
            for result in gathered:
                for key, values in result[3].items():
                    covariates.setdefault(key, []).extend(values)

            assert preds.shape == gts.shape, f"Predictions shape {preds.shape} does not match ground truth shape {gts.shape}"
            eval_loss = sum(result[4] for result in gathered) / sum(result[5] for result in gathered)

            adata = loader.dataset.adata
            ctrl_adata = adata[adata.obs["perturbation"] == "control"]
            if metric_category is None and metric_name is None:
                eval_results = compute_perturbation_metrics(
                    preds,
                    gts,
                    perturbations,
                    covariates,
                    ctrl_adata=ctrl_adata,
                )
            else:
                eval_results = compute_single_perturbation_metric(
                    preds,
                    gts,
                    perturbations,
                    covariates,
                    ctrl_adata=ctrl_adata,
                    metric_category=metric_category,
                    metric_name=metric_name,
                )
            summary[0] = (eval_loss, eval_results)
        else:
            preds = gts = perturbations = covariates = None

        # Every rank receives the same metrics for early stopping.
        if self.distributed:
            dist.broadcast_object_list(
                summary,
                src=0,
                group=self.cpu_group,
            )

        if debug and self.is_main:
            elapsed_time = time.perf_counter() - start_time
            n_samples = preds.shape[0]
            print(f"Step {self.global_step} | Evaluation Elapsed Time: {elapsed_time:.4f}s | ET/Sample: {elapsed_time / n_samples:.4f}s")

        eval_loss, eval_results = summary[0]
        return eval_loss, eval_results, preds, gts, perturbations, covariates

    def test(self, data, debug=False):
        if "covariates" not in data.uns:
            raise ValueError("Covariates not found in `data.uns['covariates']`. Please ensure that the data contains covariates.")
        cell_covariates = data.uns['covariates']
        
        dataset = PairedSetPerturbationDataset(data,
                                                set_size=self.cell_set_size,
                                                embedding_key=self.model.config.embedding_key,
                                                include_ctrl_ctrl_pairs=False, # Do not include control-control pairs in the test dataset
                                                set_covariates=cell_covariates)
        loader = DataLoader(dataset, batch_size=self.config.batch_size,
                            sampler=range(self.rank, len(dataset), self.world_size), shuffle=False)
        
        return self.evaluate(loader, debug=debug)

    def save_checkpoint(self, path: str):
        if not self.is_main:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "model_config": asdict(self.model.config),
            "trainer_config": asdict(self.config),
        }, path)

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if asdict(StateConfig(**checkpoint["model_config"])) != asdict(self.model.config):
            self._log(
                "[Warning] Checkpoint model configuration does not match this model. "
                "This may lead to unexpected behavior if the model configuration differs from the checkpoint."
            )
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint["global_step"]
        self.config = StateTrainerConfig(**checkpoint["trainer_config"])
