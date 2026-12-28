import argparse
import json
import logging
import os
import random

import numpy as np
import torch
import anndata as ad
import scanpy as sc
from tqdm import tqdm
from torch.utils.data import DataLoader

from nanomirrors.data import load_dataset, list_datasets, validate_adata
from nanomirrors.data.perturbation_dataset import PairedPerturbationDataset
from nanomirrors.evaluation import compute_perturbation_metrics

MODEL_CHOICES = ["train-mean", "no-change", "split-half"]

def get_train_val_test_data(adata: ad.AnnData, split_col: str = "split"):
    if split_col not in adata.obs:
        print(f"Split column '{split_col}' not found in adata.obs. Randomly assigning cells to splits.")
        num_cells = adata.n_obs
        pert_idx = np.flatnonzero(~adata.obs["is_control"])
        split_values = np.array(["control"] * num_cells)
        split_values[pert_idx] = np.random.choice(["train", "val", "test"], size=len(pert_idx), p=[0.7, 0.1, 0.2])
        adata.obs[split_col] = split_values
    else:
        if not set(adata.obs[split_col].unique()).issuperset({"train", "val", "test", "control"}):
            raise ValueError(f"Split column '{split_col}' must contain at least 'train', 'val', 'test', and 'control' values.")
        print(f"Using existing split column '{split_col}' with values: {adata.obs[split_col].unique()}")

    train_data = adata[(adata.obs[split_col] == "train") | (adata.obs[split_col] == "control")]
    val_data = adata[(adata.obs[split_col] == "val") | (adata.obs[split_col] == "control")]
    test_data = adata[(adata.obs[split_col] == "test") | (adata.obs[split_col] == "control")]

    return train_data, val_data, test_data

def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=False, help="Path to the local input .h5ad file.")
    parser.add_argument("--input_url", type=str, required=False, help="URL to the input .h5ad file. Ignored if --input is provided.")
    parser.add_argument("--input_name", type=str, default="adamson2016", help="Name of the input dataset.", choices=list_datasets())
    parser.add_argument("--split_col", type=str, default="split", help="Column in adata.obs to use for train/val/test splits.")
    
    parser.add_argument("--no_logging", action="store_true", help="Disable logging of the run.")
    parser.add_argument("--save_root", type=str, default="./prp_run", help="Directory to save logs and outputs.")

    parser.add_argument("--model", type=str, choices=MODEL_CHOICES, default="train-mean", help="Type of baseline model to use.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training and evaluation.")

    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")    
    parser.add_argument("--debug", action="store_true", help="Enable debug mode.")

    args = parser.parse_args()

    seed_everything(args.seed)

    '''
    Setup logging and output directories
    '''
    args.save_dir = f"{args.save_root}/{args.input_name}/{args.model}"
    os.makedirs(args.save_dir, exist_ok=True)

    logger = None
    if not args.no_logging:
        logging.basicConfig(
            filename=f"{args.save_dir}/run.log",
            level=logging.INFO,
            format="%(asctime)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        logger = logging.getLogger(__name__)
    if logger:
        print("Logging initialized, directory: ", args.save_dir, "\n")
        logger.info(f"Arguments: {args}")
    else:
        print(f"Arguments: {args}")

    '''
    Load the dataset and prepare train, validation, and test splits
    '''
    if args.input is not None:
        data = sc.read(args.input)
    elif args.input_url is not None:
        input_path = "downloaded_data/tmp.h5ad"
        print(f"Downloading input data from {args.input_url}...")
        os.makedirs("downloaded_data", exist_ok=True)
        if os.path.exists(input_path):
            os.remove(input_path)
        data = sc.read(input_path, backup_url=args.input_url)
    else:
        data = load_dataset(args.input_name)

    validate_adata(data, type="perturbation")
    print(f"dataset loaded with shape {data.shape}")
    train_data, val_data, test_data = get_train_val_test_data(data, split_col=args.split_col)
    
    num_train_perturbations = len([x for x in train_data.obs['perturbation'].unique().tolist() if x != 'control'])
    num_val_perturbations = len([x for x in val_data.obs['perturbation'].unique().tolist() if x != 'control'])
    num_test_perturbations = len([x for x in test_data.obs['perturbation'].unique().tolist() if x != 'control'])
    n_genes = train_data.shape[1]
    
    '''
    Fit the train-mean baseline when needed.
    '''
    if args.model == "train-mean":
        train_dataset = PairedPerturbationDataset(train_data, pair_covariates=train_data.uns["covariates"], include_ctrl_ctrl_pairs=False)
        if len(train_dataset) == 0:
            raise ValueError("No non-control training cells available for the train-mean baseline.")
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        train_means = {}
        train_counts = {}

        for batch in tqdm(train_loader, desc="training"):
            exprs = batch['exprs'].squeeze(axis=1) # (batch_size, 1, n_genes) -> (batch_size, n_genes)
            perts = batch['perturbations']
            covariates = batch['covariates']
            
            for i, (pert, expr) in enumerate(zip(perts, exprs)):
                cond_key = f"perturbation:{pert}"
                for key, values in covariates.items():
                    cond_key += f";{key}:{values[i]}"
                if cond_key not in train_means:
                    train_means[cond_key] = np.zeros(n_genes, dtype=np.float64)
                    train_counts[cond_key] = 0
                # Accumulate sums instead of retaining every cell as a dense array.
                train_means[cond_key] += expr.cpu().float().numpy()
                train_counts[cond_key] += 1

        # Compute the mean vectors for each condition.
        for cond_key in train_means:
            train_means[cond_key] = (train_means[cond_key] / train_counts[cond_key]).astype(np.float32)
        print(f"Computed train means for {len(train_means)} conditions.")
        if args.debug:
            for cond_key, mean_vector in train_means.items():
                print(f"Condition: {cond_key}, Mean vector shape: {mean_vector.shape}")
        # Give every condition equal weight, regardless of its number of cells.
        train_mean = np.mean(list(train_means.values()), axis=0)

        # save the computed train means to a file
        save_path = os.path.join(args.save_dir, "train_means.npy")
        np.save(save_path, train_means)
        print(f"Saved train means to {save_path}")


    '''
    Evaluate the model on the test data
    '''
    test_dataset = PairedPerturbationDataset(test_data, pair_covariates=test_data.uns["covariates"], include_ctrl_ctrl_pairs=False)
    if len(test_dataset) == 0:
        raise ValueError("No non-control test cells available for evaluation.")
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    gts = [] # [n_cells, n_genes]
    preds = []
    perturbations = []
    covariates = {}
    for batch in tqdm(test_loader, desc="evaluating"):

        batch_preds = None
        if args.model == "train-mean":
            batch_preds = np.tile(train_mean, (batch['exprs'].shape[0], 1))
        elif args.model in ['no-change', 'split-half']:
            batch_preds = batch['ctrl_exprs'].squeeze(axis=1).cpu().float().detach().numpy()
        else:
            raise NotImplementedError(f"Model {args.model} is not implemented yet.")
    
        preds.append(batch_preds)
        gts.append(batch['exprs'].squeeze(axis=1).cpu().float().detach().numpy())
        perturbations.extend(batch['perturbations'])
        for key, values in batch['covariates'].items():
            covariates.setdefault(key, []).extend(values)
    
    preds = np.concatenate(preds, axis=0)
    gts = np.concatenate(gts, axis=0)

    if args.model == "split-half":
        condition2idx = {}
        for i, pert in enumerate(perturbations):
            key = f"perturbation:{pert}"
            for cov_name, values in covariates.items():
                key += f";{cov_name}:{values[i]}"
            condition2idx.setdefault(key, []).append(i)
   
        # Split each condition's indices into two halves: one for ground truth and one for predictions.
        rng = np.random.default_rng(args.seed)
        gts_idx, preds_idx = [], []
        for key, idx_list in condition2idx.items():
            idx_list = rng.permutation(idx_list).tolist()
            half = len(idx_list) // 2
            gts_idx.extend(idx_list[:half])
            preds_idx.extend(idx_list[half:half*2]) # omit the remaining index if the list length is odd.
        
        if not gts_idx:
            raise ValueError("Split-half evaluation requires at least two test cells in a condition.")
        preds = gts[preds_idx].copy()
        gts = gts[gts_idx].copy()
        perturbations = [perturbations[i] for i in gts_idx]
        covariates = {key: [values[i] for i in gts_idx] for key, values in covariates.items()}

        print(f"Split-half selection: {len(gts_idx)} ground truth indices, {len(preds_idx)} prediction indices.")


    assert preds.shape == gts.shape, f"Predictions shape {preds.shape} does not match ground truth shape {gts.shape}"
    print("Evaluating perturbation response prediction metrics...")
    print(f"preds shape: {preds.shape}, gts shape: {gts.shape}")
    ctrl_adata = test_dataset.adata[test_dataset.adata.obs['perturbation'] == 'control']
    test_eval_results = compute_perturbation_metrics(preds, 
                                                    gts, 
                                                    perturbations,
                                                    covariates,
                                                    ctrl_adata=ctrl_adata,
                                                    debug=args.debug,
                                                    )

    # Save evaluation results.
    np.savez(f"{args.save_dir}/eval_results.npz", 
             preds=preds, 
             gts=gts, 
             perturbations=perturbations, 
             covariates=covariates, 
             **test_eval_results)
    
    if args.save_dir:
        with open(f"{args.save_dir}/eval_metrics.json", "w") as f:
            json.dump({
                "eval_results": test_eval_results,
                "num_train_perturbations": num_train_perturbations,
                "num_val_perturbations": num_val_perturbations,
                "num_test_perturbations": num_test_perturbations,
                }, f, indent=4, default=float)
    
    print(f"Done. Saved results to {args.save_dir} .")



