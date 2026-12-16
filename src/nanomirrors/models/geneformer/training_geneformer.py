from dataclasses import asdict, dataclass
from typing import Optional, Tuple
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

from nanomirrors.data.perturbation_dataset import PairedPerturbationDataset
from nanomirrors.models.geneformer.input_encoding_geneformer import GeneformerInputEncoderForPerturbation

from nanomirrors.evaluation import compute_perturbation_metrics, compute_single_perturbation_metric

@dataclass
class GeneformerTrainerConfig:
    lr: float = 1e-3
    max_steps: int = 20000
    batch_size: int = 32
    amp: bool = True # Use automatic mixed precision during training
    scheduler_gamma: float = 0.9

    early_stopping_patience: int = 40 # Number of validation steps to wait before early stopping
    gradient_clip_norm: float = 10.0

    val_every: int = 100
    log_every: int = 20

class GeneformerTrainerForPerturbationResponsePrediction:

    def __init__(self, 
                 model: nn.Module,
                 config: GeneformerTrainerConfig,
                 device: torch.device,
                 logger : Optional[logging.Logger] = None,
                 save_dir: str = "./"):
        self.model = model
        self.config = config
        self.device = device
        self.train_input_encoder = None
        self.eval_input_encoder = None
        self.logger = logger
        self.save_dir = save_dir

        if "v2" in model.config.model_name:
             self.tokenizer_name = "geneformer_V2"
        elif "v1" in model.config.model_name:
             self.tokenizer_name = "geneformer_V1"
        else:
             raise ValueError(f"Unknown model name: {model.config.model_name}")
        
        self.loss_fn = nn.MSELoss(reduction="mean")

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
            # Cell embeddings use the penultimate BERT layer, leaving the final
            # layer and masked-language-model head outside the loss graph.
            self.train_model = DDP(self.model, device_ids=device_ids, find_unused_parameters=True)
            self.cpu_group = dist.new_group(backend="gloo", timeout=timedelta(hours=2))
        else:
            self.train_model = self.model
            self.cpu_group = None

        self.optimizer = torch.optim.Adam(self.model.parameters(), 
                                                  lr=self.config.lr)
        self.scheduler = None
        
        self.amp = config.amp
        self.amp_dtype = (
            torch.bfloat16
            if self.device.type == "cpu"
            or (
                self.device.type == "cuda"
                and torch.cuda.is_bf16_supported()
            )
            else torch.float16
        )
        self.scaler_enabled = (
            self.amp
            and self.device.type == "cuda"
            and self.amp_dtype == torch.float16
        )
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.scaler_enabled
        ) # Only use scaler if AMP is enabled and using float16 on CUDA since bf16 does not require it

        self.global_step = 0

        self._log(f"Trainer initialized with device: {self.device}, amp: {self.amp}, amp_dtype: {self.amp_dtype}, scaler_enabled: {self.scaler_enabled}")

    def _log(self, message):
        if not self.is_main:
            return
        if self.logger:
            self.logger.info(message)
        else:
            print(message)
        
    def loss_func(self, outputs, targets):
        loss = self.loss_fn(outputs, targets)

        return loss
    
    def train_step(self, batch, debug: bool = False):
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
                ctrl_input_ids = encoded_batch["ctrl_input_ids"],
                ctrl_attention_mask = encoded_batch["ctrl_attention_mask"],
                edited_input_ids = encoded_batch["edited_input_ids"],
                edited_attention_mask = encoded_batch["edited_attention_mask"]
            ) # [B, n_genes]

            loss = self.loss_func(outputs, encoded_batch["targets"])

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer) # has to explicitly unscale before clipping gradients.
        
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

        self.scheduler.step()

        if debug:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = torch.tensor(time.perf_counter() - start_time, dtype=torch.float64, device=self.device)
            if self.distributed:
                dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            self._log(f"Step {self.global_step} | Loss: {loss.item():.4f} | LR: {self.scheduler.get_last_lr()[0]:.4f} | Scaler: {self.scaler.get_scale()} | Norm: {norm:.4f} | Step time: {elapsed.item():.4f}s")

        return loss.item()

    @torch.no_grad
    def val_step(self, batch, debug: bool = False):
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
                ctrl_input_ids = encoded_batch["ctrl_input_ids"],
                ctrl_attention_mask = encoded_batch["ctrl_attention_mask"],
                edited_input_ids = encoded_batch["edited_input_ids"],
                edited_attention_mask = encoded_batch["edited_attention_mask"],
            )
            loss = self.loss_func(outputs, encoded_batch["targets"])

        if debug and self.is_main:
            print(f"\nValidation | Loss: {loss.item():.4f}")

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
                ctrl_input_ids = encoded_batch["ctrl_input_ids"],
                ctrl_attention_mask = encoded_batch["ctrl_attention_mask"],
                edited_input_ids = encoded_batch["edited_input_ids"],
                edited_attention_mask = encoded_batch["edited_attention_mask"],
            )
            loss = self.loss_func(outputs, encoded_batch["targets"])
        
        if debug and self.is_main:
            print(f"\nTest | Loss: {loss.item():.4f}\n")
        
        return loss.detach().item(), outputs, encoded_batch["targets"], encoded_batch["targets"].numel()

    def train(self, 
              train_data: ad.AnnData, 
              val_data: ad.AnnData | None = None, 
              cell_covariates: Optional[torch.Tensor] = None, 
              checkpoint_path: Optional[str] = None, debug: bool = False):
        
        if "covariates" not in train_data.uns:
            raise ValueError("Covariates not found in  `train_data.uns['covariates']`. Please ensure that the training data contains covariates.")
        if val_data is not None and "covariates" not in val_data.uns:
            raise ValueError("Covariates not found in  `val_data.uns['covariates']`. Please ensure that the validation data contains covariates.")      
               
        train_dataset = PairedPerturbationDataset(train_data, pair_covariates=train_data.uns["covariates"])
        train_sampler = DistributedSampler(train_dataset, shuffle=True) if self.distributed else None
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size,
                                  sampler=train_sampler, shuffle=train_sampler is None)
        
        val_loader = None
        if val_data is not None:
            val_dataset = PairedPerturbationDataset(val_data, pair_covariates=val_data.uns["covariates"], include_ctrl_ctrl_pairs=False)
            val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size,
                                    sampler=range(self.rank, len(val_dataset), self.world_size), shuffle=False)

        # Initialize the input encoder.
        self.train_input_encoder = GeneformerInputEncoderForPerturbation(
            gene_names = train_data.var['gene_ensembl'].dropna().tolist(),
            perturbation_method = train_data.uns['perturbation_method'],
            model_name = self.tokenizer_name
        )
        self.eval_input_encoder = self.train_input_encoder # same input encoder for Geneformer model.
        
        scheduler_step_size = len(train_loader) # step decay LR per one epoch.
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=scheduler_step_size, gamma=self.config.scheduler_gamma)
        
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
            for idx, batch in enumerate(train_loader):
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
                        self._log(f"Performing validation at step {self.global_step} ...")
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
        if debug:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

            if self.distributed:
                dist.barrier()  # Start the measured step together.

            start_time = time.perf_counter()
            
        if self.distributed:
            for buffer in self.model.buffers():
                dist.broadcast(buffer, src=0)

        preds = []
        gts = []
        perturbations = []
        covariates = {}
        loss_sum = 0.0
        loss_count = 0

        for batch in tqdm(loader, desc="Evaluating", disable=not self.is_main or debug):
            loss, outputs, targets, n_valid = self.test_step(
                batch, debug=debug
            )

            loss_sum += loss * n_valid
            loss_count += n_valid

            preds.append(outputs.detach().float().cpu().numpy())
            gts.append(targets.detach().float().cpu().numpy())
            perturbations.extend(batch["perturbations"])

            for key, values in batch["covariates"].items():
                covariates.setdefault(key, []).extend(values)

        # Gather lists of CPU batches;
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
            perturbations = [batch for result in gathered for batch in result[2]]

            covariates = {}
            for result in gathered:
                for key, values in result[3].items():
                    covariates.setdefault(key, []).extend(values)

            assert preds.shape == gts.shape, f"Predictions shape {preds.shape} does not match ground truth shape {gts.shape}"
            # All dense output genes are valid, regardless of input token lengths.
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

    def test(self, data: ad.AnnData, debug=False):
        if 'covariates' not in data.uns:
            raise ValueError("The AnnData object must contain 'covariates' in its .uns attribute")
            
        dataset = PairedPerturbationDataset(data, pair_covariates=data.uns["covariates"], include_ctrl_ctrl_pairs=False)
        loader = DataLoader(dataset, batch_size=self.config.batch_size,
                            sampler=range(self.rank, len(dataset), self.world_size), shuffle=False)
        
        if not hasattr(self, "eval_input_encoder") or self.eval_input_encoder is None:
            # Initialize the test input encoder, in case it has not been initialized during training.
            self.eval_input_encoder =  GeneformerInputEncoderForPerturbation(
                gene_names = data.var['gene_ensembl'].dropna().tolist(),
                perturbation_method = data.uns['perturbation_method'],
                model_name = self.tokenizer_name
            )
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
        if checkpoint["model_config"] != asdict(self.model.config):
            self._log(
                "[Warning] Checkpoint model configuration does not match this model. "
                "This may lead to unexpected behavior if the model configuration differs from the checkpoint."
            )
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint["global_step"]
        self.config = GeneformerTrainerConfig(**checkpoint["trainer_config"])
