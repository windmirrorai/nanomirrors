from typing import Tuple, List, Dict, Literal
from typing import Any, Optional
import numpy as np
import scanpy as sc
from scipy.stats import pearsonr, spearmanr
import anndata as ad
from scipy.spatial.distance import cdist, cosine, pdist
import pandas as pd
from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import pdist, squareform
from tqdm import tqdm

def _group_results_by_condition(
        preds: np.ndarray, 
        gts: np.ndarray,
        perturbations: List[str], 
        covariates: Dict[str, List[Any]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Group the predictions and ground truth values by condition.
    The condition is defined by the combination of perturbations and covariates.
    Each condition is `{`perturbation`:pert_value}_{`covariate1`:cov_value1}_{`covariate2`:cov_value2}_...` where the covariates are concatenated in order.

    Args:
        preds: Predicted values, shape (n_cells, n_genes).
        gts: Ground truth values, shape (n_cells, n_genes).
        perturbations: List of perturbation labels corresponding to each sample.
        covariates: Dictionaries of lists containing covariate information for each sample, excluding the `perturbation`.
        e.g. {"batch": [1, 2, ...], "cell_line": ["A", "B", ...]}.

    Returns:
        A tuple of two dictionaries:
        - The first dictionary maps each condition to the corresponding predicted values.
        - The second dictionary maps each condition to the corresponding ground truth values.
    """
    preds_groups = {}
    gt_groups = {}

    
    for i in range(len(preds)):
        pred = preds[i]
        gt = gts[i]
        perturbation = perturbations[i]
        if covariates:
            covariate = {k: v[i] for k, v in covariates.items()}
        else:
            covariate = None

        condition = f"perturbation:{perturbation}"
        if covariate:
            condition += ";" + ";".join(f"{k}:{v}" for k, v in covariate.items())
        if condition not in preds_groups:
            preds_groups[condition] = []
            gt_groups[condition] = []
        preds_groups[condition].append(pred)
        gt_groups[condition].append(gt)

    for condition in preds_groups:
        preds_groups[condition] = np.array(preds_groups[condition])
        gt_groups[condition] = np.array(gt_groups[condition])

    return preds_groups, gt_groups

def get_de_results_by_condition(
        adata: ad.AnnData, 
        condition: str, 
        fdr: float = 0.05,
        de_column: str = "de",
        de_result_key: str = "results",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Get the differentially expressed genes for a given condition.

    Args:
        adata: AnnData object containing differential expression results.
        condition: Condition string to filter the DE results.
        fdr: False discovery rate threshold.
        de_column: Column name in `adata.var` containing DE p-values or statistics.
        de_result_key: Key in `adata.uns` where DE results are stored.

    Returns:
        A tuple containing two lists:
        - The first list contains all DEGs.
        - The second list contains DEGs passing the FDR threshold.
    """
    cond_keys, cond_values = zip(*(item.split(":") for item in condition.split(";")))
    cond_dict = dict(zip(cond_keys, cond_values))
    all_de_results = adata.uns[de_column][de_result_key]

    mask = None
    for key, value in cond_dict.items():
        if mask is None:
            mask = (all_de_results[key] == value)
        else:
            mask &= (all_de_results[key] == value)

    de_result = all_de_results[mask]
    de_result_significant = de_result[de_result["pvals_adj"] < fdr]

    return de_result, de_result_significant


def mse(preds: np.ndarray, gts: np.ndarray) -> float:
    """
    Compute the mean squared error between predictions and ground truth.

    Args:
        preds: Predicted values, shape (n_samples, n_features).
        gts: Ground truth values, shape (n_samples, n_features).

    Returns:
        Mean squared error.
    """
    assert preds.shape == gts.shape, "Predictions and ground truth must have the same shape."
    return np.mean((preds - gts) ** 2, axis=1).mean()

def energy_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Compute the energy distance between two sample distributions X and Y.

    Parameters
    ----------
    X : np.ndarray (N_X, D)
        First sample distribution.
    Y : np.ndarray (N_Y, D)
        Second sample distribution.

    Returns
    -------
    float
        Bias-corrected multivariate E-distance between X and Y.

    """
    if X.shape[0] < 2 or Y.shape[0] < 2:
        return np.nan
    
    xy = cdist(X, Y, metric="euclidean").mean()
    xx = pdist(X, metric="euclidean").mean() # N(N-1) bias corrected
    yy = pdist(Y, metric="euclidean").mean()

    return 2 * xy - xx - yy

def get_ctrl_adata_by_covariates_in_condition(ctrl_adata: ad.AnnData, condition: str, covariates: Dict[str, List[Any]]) -> ad.AnnData:
    """
    Retrieve control AnnData subset based on the specified condition and covariates.
    condition is in format "perturbation:<value>;<covariate1>:<value1>;...".
    covariates are the key names in the condition string that should be used for filtering the control data. Perturbation key is ignored.

    Args:
        ctrl_adata: Control AnnData object containing all baseline expression data.
        condition: Condition string specifying the desired subset, formatted as "perturbation:<value>;<covariate1>:<value1>;...".
        covariates: Dictionary mapping covariate names to lists of values to consider for filtering the control data.

    Returns:
        Subset of the control AnnData object matching the specified covariates (excluding the perturbation key).
    """

    ctrl_adata_by_condition = None
    
    if covariates and len(covariates.keys()) > 0:
        cond_keys, cond_values = zip(*(item.split(":") for item in condition.split(";")))
        cond_dict = dict(zip(cond_keys, cond_values))
        mask = np.ones(ctrl_adata.shape[0], dtype=bool)
        for key, value in cond_dict.items():
            if key in ["perturbation"]: # Skip the perturbation key as it is not a covariate for filtering control data
                continue
            mask &= (ctrl_adata.obs[key] == value)
        ctrl_adata_by_condition = ctrl_adata[mask]
    else:
        ctrl_adata_by_condition = ctrl_adata

    return ctrl_adata_by_condition

def compute_expression_fidelity_metrics_by_group(
    pred_groups: Dict[str, np.ndarray],
    gt_groups: Dict[str, np.ndarray],
    ctrl_adata: ad.AnnData,
    covariates: Dict[str, List[Any]] = {},
    fdr=0.05,
    top_deg=100,
    debug=False,
) -> Dict[str, Dict[str, float]]:
    """
    Compute expression fidelity metrics for the given predicted and ground truth groups.

    Args:
        pred_groups: Dictionary mapping each condition to the corresponding predicted values.
        gt_groups: Dictionary mapping each condition to the corresponding ground truth values.
        ctrl_adata: Control AnnData object containing the baseline expression data.
        covariates: Dictionaries of lists containing covariate information for each sample. These covariates will be used to select correct control data.
        fdr: False discovery rate threshold for identifying significant DE genes.
        top_deg: Number of top DE genes to consider for top DE gene metrics.
        debug: Boolean flag indicating whether to print debug information during computation.

    Returns:
        A dictionary mapping condition to the following expression fidelity metrics.
        - `mse_all_genes`
        - `pearson_delta_all_genes`
        - `mse_de_genes`
        - `pearson_delta_de_genes`
        - `energy_distance`
    """
    metrics_by_group = {}
    genes_name = ctrl_adata.var_names

    for condition in tqdm(pred_groups, desc="Computing expression fidelity metrics by group"):
        preds = pred_groups[condition]
        gts = gt_groups[condition]
        
        ctrl_adata_by_condition = get_ctrl_adata_by_covariates_in_condition(ctrl_adata, condition, covariates)

        ctrl_mean_by_condition = np.asarray(ctrl_adata_by_condition.X.mean(axis=0)).flatten()
        preds_delta = preds.mean(axis=0) - ctrl_mean_by_condition
        gts_delta = gts.mean(axis=0) - ctrl_mean_by_condition

        # 1. Compute metrics for all genes
        mse_all_genes = mse(preds, gts)
        pearson_delta_all_genes = pearsonr(preds_delta, gts_delta)[0]

        # 2. Compute metrics for DE genes
        de_result, de_result_significant = get_de_results_by_condition(ctrl_adata, condition, fdr=fdr)
        de_genes_sig = de_result_significant["gene"]
        if debug:
            print(f"[Eval] Number of significant DE genes: {len(de_genes_sig)}")
        de_genes_sig_mask = genes_name.isin(de_genes_sig)
        cond_top_deg = min(top_deg, len(de_genes_sig))
        top_de_genes = (de_result_significant
                        .assign(_abs_lfc=de_result_significant["logfoldchanges"].abs())
                        .sort_values(["pvals_adj", "_abs_lfc"], ascending=[True, False]).
                        head(cond_top_deg)["gene"])
        top_de_genes_mask = genes_name.isin(top_de_genes)

        if len(de_genes_sig) <= 1:

            print(f"[Warning] Not enough significant DE genes found for condition {condition} (found {len(de_genes_sig)}). Skipping DE gene metrics.")
            continue

        preds_de = preds[:, de_genes_sig_mask]
        gts_de = gts[:, de_genes_sig_mask]
        if debug:
            print(f"[Eval] preds_de shape: {preds_de.shape}, gts_de shape: {gts_de.shape}")
        
        mse_de_genes = mse(preds_de, gts_de)
        pearson_delta_de_genes = pearsonr(
            preds_delta[de_genes_sig_mask], 
            gts_delta[de_genes_sig_mask]
        )[0]

        preds_top_de = preds[:, top_de_genes_mask]
        gts_top_de = gts[:, top_de_genes_mask]
        if debug:
            print(f"[Eval] preds_top_de shape: {preds_top_de.shape}, gts_top_de shape: {gts_top_de.shape}")
        
        mse_top_de_genes = mse(preds_top_de, gts_top_de)
        pearson_delta_top_de_genes = pearsonr(
            preds_delta[top_de_genes_mask], 
            gts_delta[top_de_genes_mask]
        )[0]

        # Compute energy distance
        e_dist = energy_distance(preds, gts)

        metrics_by_group[condition] = {
            "mse_all_genes": float(mse_all_genes),
            "pearson_delta_all_genes": float(pearson_delta_all_genes),
            "mse_de_genes": float(mse_de_genes),
            "pearson_delta_de_genes": float(pearson_delta_de_genes),
            "energy_distance": float(e_dist),
            "mse_top_de_genes": float(mse_top_de_genes),
            "pearson_delta_top_de_genes": float(pearson_delta_top_de_genes),
        }

    return metrics_by_group

def compute_DEG(
    exprs: np.ndarray,
    ctrl_adata: ad.AnnData,
    condition: str,
    covariates: Dict[str, List[Any]] = {},
    perturbation_col="perturbation",
    control_label="control",
    fdr=0.05,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute differential expression results for the given expression values with respect to the control AnnData.

    Args:
        exprs (np.ndarray): input expression values, need to be in the same order as the genes in `ctrl_adata.var`.
        ctrl_adata (ad.AnnData): Control AnnData object containing baseline expression data for the control condition.
        condition (str): Condition string specifying the desired subset, formatted as "perturbation:<value>_<covariate1>:<value1>_...".
        covariates (Dict[str, List[Any]], optional): Dictionary mapping covariate names to lists of values for filtering the control data. Defaults to an empty dictionary.
        perturbation_col (str, optional): Column name for perturbations in the AnnData object. Defaults to "perturbation".
        control_label (str, optional): Label for the control condition. Defaults to "control".
        fdr (float, optional): False discovery rate threshold for identifying significant DE genes. Defaults to 0.05.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: A tuple containing two DataFrames:
            - The first DataFrame contains all DE results.
            - The second DataFrame contains significant DE results based on the specified FDR threshold.
    """
    assert exprs.shape[1] == ctrl_adata.shape[1], "The number of genes in `exprs` must match the number of genes in `ctrl_adata`."
    assert ctrl_adata.obs[perturbation_col].isin([control_label]).all(), "Control AnnData should only contain control cells."

    # concat the input expression values with the control AnnData
    ctrl_adata_by_covariates = get_ctrl_adata_by_covariates_in_condition(ctrl_adata, condition, covariates)
    exprs_adata = ad.AnnData(exprs, 
                            var=ctrl_adata_by_covariates.var.copy(), 
                            obs=pd.DataFrame({perturbation_col: ["pert"] * exprs.shape[0]}, index=[f"pred_{i}" for i in range(exprs.shape[0])]))
    combined_adata = ad.concat([ctrl_adata_by_covariates, exprs_adata], join="outer")
    combined_adata.obs["perturbation"] = (combined_adata.obs["perturbation"].astype("category"))

    combined_adata.obs["_de_group"] = pd.Categorical(
        np.where(
            combined_adata.obs[perturbation_col] == control_label,
            "control",
            "pert",
        ),
        categories=["control", "pert"],
    )

    # perform DE analysis
    sc.tl.rank_genes_groups(
        combined_adata,
        groupby="_de_group",
        groups=["pert"],
        reference="control",
        method="wilcoxon",
        n_genes=combined_adata.n_vars,
        use_raw=False,
    )

    de = sc.get.rank_genes_groups_df(combined_adata, group="pert").rename(
            columns={"names": "gene", "scores": "score"})

    all_de_results = de
    all_de_results_significant = all_de_results[all_de_results["pvals_adj"] < fdr]

    return all_de_results, all_de_results_significant

def overall_deg_overlap_at_N(
    pred_genes: Dict[str, float],
    gt_genes: Dict[str, float],
    n: int = 20,
) -> float:
    """
    Compute normalized signed DEG overlap@N.

    Count genes among the top N predictions that match both a ground-truth
    DEG's identity and direction of change. Normalize by min(N, number of
    ground-truth DEGs), the maximum number of possible matches.
    
    Assumes both dicts are sorted by |logFC| descending.
    """
    assert n > 0, "Parameter `n` must be a positive integer."
    
    if not gt_genes:
        return np.nan
    
    overlap_count = 0
    for gene, logfc in list(pred_genes.items())[:n]:
        if gene in gt_genes and np.sign(logfc) == np.sign(gt_genes[gene]):
            overlap_count += 1

    return float(overlap_count) / min(n, len(gt_genes))

def upregulated_deg_overlap_at_N(
    pred_genes: Dict[str, float],
    gt_genes: Dict[str, float],
    n: int = 20,
) -> float:
    """
    Compute normalized upregulated DEG overlap@N.

    Compare the top N positive predictions against all positive GT DEGs.
    Normalize by min(N, number of positive GT DEGs).

    Predictions must be sorted by descending absolute effect size.
    Returns NaN when there are no positive GT DEGs.
    """
    assert n > 0, "Parameter `n` must be a positive integer."

    gt_up = {gene for gene, logfc in gt_genes.items() if logfc > 0}
    if not gt_up:
        return np.nan

    pred_up = [
        gene for gene, logfc in pred_genes.items() if logfc > 0
    ][:n]

    overlap_count = sum(gene in gt_up for gene in pred_up)

    return float(overlap_count) / min(n, len(gt_up))

def downregulated_deg_overlap_at_N(
    pred_genes: Dict[str, float],
    gt_genes: Dict[str, float],
    n: int = 20,
) -> float:
    """
    Compute normalized downregulated DEG overlap@N.

    Compare the top N negative predictions against all negative GT DEGs.
    Normalize by min(N, number of negative GT DEGs).

    Predictions must be sorted by descending absolute effect size.
    Returns NaN when there are no negative GT DEGs.
    """
    assert n > 0, "Parameter `n` must be a positive integer."

    gt_down = {gene for gene, logfc in gt_genes.items() if logfc < 0}
    if not gt_down:
        return np.nan

    pred_down = [
        gene for gene, logfc in pred_genes.items() if logfc < 0
    ][:n]

    overlap_count = sum(gene in gt_down for gene in pred_down)

    return float(overlap_count) / min(n, len(gt_down))


def overall_ndcg_at_N(
    pred_genes: Dict[str, float],
    gt_genes: Dict[str, float],
    n: int = 20,
) -> float:
    """
    Compute signed NDCG@N comparing top N predictions against top N ground-truth DEGs,
    using linear rank relevance (m - i) and counting hits only when gene and sign match.

    Assumes both `pred_genes` and `gt_genes` are sorted by descending |effect size|.
    """
    assert n > 0, "Parameter `n` must be a positive integer."

    gt_top = dict(list(gt_genes.items())[:n])
    if not gt_top:
        return np.nan

    m = min(n, len(gt_top))
    relevance = {
        gene: m - i
        for i, gene in enumerate(gt_top)
    }

    idcg = sum(relevance[gene] / np.log2(i + 1 + 1) for i, gene in enumerate(gt_top))

    pred_items = list(pred_genes.items())[:n]
    dcg = 0.0
    for i, (gene, logfc) in enumerate(pred_items):
        if gene in gt_top and np.sign(logfc) == np.sign(gt_top[gene]):
            dcg += relevance[gene] / np.log2(i + 2)

    return float(dcg) / idcg

def upregulated_ndcg_at_N(
    pred_genes: Dict[str, float],
    gt_genes: Dict[str, float],
    n: int = 20,
) -> float:
    """
    Compute NDCG@N comparing top upregulated N predictions against top N ground-truth upregulated DEGs,
    using linear rank relevance (m - i) and counting hits only when gene and sign match.

    Assumes both `pred_genes` and `gt_genes` are sorted by descending |effect size|.
    """
    assert n > 0, "Parameter `n` must be a positive integer."

    gt_up = {gene: logfc for gene, logfc in gt_genes.items() if logfc > 0}
    if not gt_up:
        return np.nan

    pred_up = {gene: logfc for gene, logfc in pred_genes.items() if logfc > 0}
    if not pred_up:
        return 0.0

    gt_top = dict(list(gt_up.items())[:n])
    m = min(n, len(gt_top))
    relevance = {gene: m - i for i, gene in enumerate(gt_top)}

    idcg = sum(relevance[gene] / np.log2(i + 2) for i, gene in enumerate(gt_top))

    pred_items = list(pred_up.items())[:n]
    dcg = 0.0
    for i, (gene, logfc) in enumerate(pred_items):
        if gene in gt_top and np.sign(logfc) == np.sign(gt_top[gene]):
            dcg += relevance[gene] / np.log2(i + 2)

    return float(dcg) / idcg

def downregulated_ndcg_at_N(
    pred_genes: Dict[str, float],
    gt_genes: Dict[str, float],
    n: int = 20,
) -> float:
    """
    Compute NDCG@N comparing top downregulated N predictions against top N ground-truth downregulated DEGs,
    using linear rank relevance (m - i) and counting hits only when gene and sign match.

    Assumes both `pred_genes` and `gt_genes` are sorted by descending |effect size|.
    """
    assert n > 0, "Parameter `n` must be a positive integer."

    gt_down = {gene: logfc for gene, logfc in gt_genes.items() if logfc < 0}
    if not gt_down:
        return np.nan

    pred_down = {gene: logfc for gene, logfc in pred_genes.items() if logfc < 0}
    if not pred_down:
        return 0.0

    gt_top = dict(list(gt_down.items())[:n])
    m = min(n, len(gt_top))
    relevance = {gene: m - i for i, gene in enumerate(gt_top)}

    idcg = sum(relevance[gene] / np.log2(i + 2) for i, gene in enumerate(gt_top))

    pred_items = list(pred_down.items())[:n]
    dcg = 0.0
    for i, (gene, logfc) in enumerate(pred_items):
        if gene in gt_top and np.sign(logfc) == np.sign(gt_top[gene]):
            dcg += relevance[gene] / np.log2(i + 2)

    return float(dcg) / idcg


def deg_set_overlap(pred_de_result_df: pd.DataFrame, gt_de_result_df: pd.DataFrame) -> float:
    """
    Compute the overlap between the predicted and ground truth sets of differentially expressed genes.
    Essentially, DEG Recall@N, where N is the number of ground truth DE genes.

    Args:
        pred_de_result_df (pd.DataFrame): Predicted DE results DataFrame.
        gt_de_result_df (pd.DataFrame): Ground truth DE results DataFrame.

    Returns:
        float: The fraction of overlapping DE genes between the predicted and ground truth sets.
    """
    
    assert not gt_de_result_df.empty, "Ground truth DE result DataFrame cannot be empty."
    if pred_de_result_df.empty:
        return 0.0
    
    pred_genes = set(pred_de_result_df["gene"])
    gt_genes = set(gt_de_result_df["gene"])
    assert len(gt_genes) > 0, "Ground truth DE gene set cannot be empty."

    # sort by logfc, take the top len(gt_genes) predicted genes
    if len(pred_genes) > len(gt_genes):
        pred_de_result_df = pred_de_result_df.sort_values(by="logfoldchanges", ascending=False).head(len(gt_genes))
        pred_genes = set(pred_de_result_df["gene"])

    overlap_fraction = float(len(pred_genes & gt_genes)) / len(gt_genes)
    return overlap_fraction

def logfc_metrics(
    pred_genes: dict[str, float],
    gt_genes: dict[str, float],
) -> dict[str, float]:
    """
    Compute effect-rank correlation and direction agreement over every GT gene.
    Predictions must cover all significant GT genes in the evaluated gene panel;
    prediction-side FDR filtering or top-N truncation must not be applied.

    Args:
        pred_genes (dict[str, float]): Unfiltered predicted signed effects by gene.
        gt_genes (dict[str, float]): Significant ground-truth signed effects by gene.

    Returns:
        dict with:
            - logfc_spearman: Spearman rank correlation of the supplied effects.
            - direction_agreement: Fraction of all GT genes with matching effect signs.
        Both scores are NaN for empty GT; Spearman is undefined for fewer than
        two genes or constant effects. Missing GT-gene predictions raise ValueError.
    """
    if not gt_genes:
        return {"logfc_spearman": np.nan, "direction_agreement": np.nan}
    missing_genes = gt_genes.keys() - pred_genes.keys()
    if missing_genes:
        raise ValueError(f"Missing predictions for significant GT genes: {sorted(missing_genes)}")

    pred_logfc = np.asarray([pred_genes[gene] for gene in gt_genes], dtype=float)
    gt_logfc = np.asarray(list(gt_genes.values()), dtype=float)

    direction = float(
        np.mean(np.sign(pred_logfc) == np.sign(gt_logfc))
    )

    if len(pred_logfc) < 2 or np.ptp(pred_logfc) == 0 or np.ptp(gt_logfc) == 0:
        spearman = np.nan
    else:
        spearman = float(
            spearmanr(pred_logfc, gt_logfc)[0]
        )

    return {
        "logfc_spearman": spearman,
        "direction_agreement": direction,
    }


def logfc_spearman(pred_de_result_df: pd.DataFrame, gt_de_result_df: pd.DataFrame) -> float:
    """
    Compute the Spearman correlation of log fold changes between the predicted and ground truth DE results. 
    Only genes in the ground truth set are considered.

    Args:
        pred_de_result_df (pd.DataFrame): Predicted DE results DataFrame.
        gt_de_result_df (pd.DataFrame): Ground truth DE results DataFrame.

    Returns:
        float: Spearman correlation of log fold changes.
    """
    genes2logfc_gt = dict(zip(gt_de_result_df["gene"], gt_de_result_df["logfoldchanges"]))

    pred_logfc = []
    gt_logfc = []
    for gene in pred_de_result_df["gene"]:
        if gene in genes2logfc_gt:
            pred_logfc.append(pred_de_result_df.loc[pred_de_result_df["gene"] == gene, "logfoldchanges"].values[0])
            gt_logfc.append(genes2logfc_gt[gene])

    if not pred_logfc:
        return 0.0
    return spearmanr(pred_logfc, gt_logfc)[0]

def compute_differential_expression_metrics_by_group(
    pred_groups: Dict[str, np.ndarray],
    gt_groups: Dict[str, np.ndarray],
    ctrl_adata: ad.AnnData,
    covariates: Dict[str, List[Any]] = {},
    fdr=0.05,
    top_N: int = 20,
    debug: bool = False,
):
    """
    Compute differential expression metrics for each condition, with ONLY the ground truth DEGs filtered by FDR threshold.

    Args:
        pred_groups (Dict[str, np.ndarray]): A dictionary mapping condition to predicted expression values.
        gt_groups (Dict[str, np.ndarray]): A dictionary mapping condition to ground truth expression values.
        ctrl_adata (ad.AnnData): Control AnnData object.
        covariates (Dict[str, List[Any]], optional): Dictionary mapping covariate names to lists of values for filtering control data. Defaults to {}.
        fdr (float, optional): False discovery rate threshold for identifying significant DE genes. Defaults to 0.05.
        top_N (int, optional): Number of top genes to consider for DEG overlap calculation. Defaults to 20.

    Returns:
        Dict[str, Dict[str, float]]: A dictionary mapping condition to the following differential expression metrics:
            - `deg_overlap` 
            - `logfc_spearman`
            - `direction_agreement`
    """
    de_metrics_by_group = {}
    gene_names = ctrl_adata.var_names

    for condition in tqdm(pred_groups, desc="Computing differential expression metrics by group"):
        preds = pred_groups[condition]
        gts = gt_groups[condition]

        if preds.shape[0] == 0:
            if debug:
                print("[Warning] No predictions. Skipping DEG metrics.")
            continue

        if preds.min() < 0:
            if debug:
                print(f"[Eval] Warning: Negative values found in predictions for condition '{condition}'. Minimum value: {preds.min()}. Clipping to zero.")
            preds = np.clip(preds, a_min=0, a_max=None)

        # 0. Get differential expression results for the ground truth.
        gt_de_result, gt_de_result_sig= get_de_results_by_condition(ctrl_adata, condition, fdr=fdr)
        gt_de_result_sig = gt_de_result_sig[gt_de_result_sig["gene"].isin(gene_names)]
        
        if gt_de_result_sig.empty:
            if debug:
                print(f"[Eval] Warning: No significant DE genes found in ground truth for condition '{condition}'. Skip DEG metrics.")
            continue
        # Match Scanpy's logFC calculation for natural-log log1p-normalized expression.
        ctrl_by_condition = get_ctrl_adata_by_covariates_in_condition(ctrl_adata, condition, covariates)
        ctrl_mean = np.asarray(ctrl_by_condition.X.mean(axis=0)).ravel()
        pred_mean = preds.mean(axis=0)
        preds_delta = np.log2(
            (np.expm1(pred_mean) + 1e-9)
            / (np.expm1(ctrl_mean) + 1e-9)
        )

        # Use the same gene identifiers as the DE tables produced by compute_DEG.
        genes2preds_delta = dict(zip(gene_names, preds_delta))
        sorted_genes2preds_delta = dict(sorted(genes2preds_delta.items(), key=lambda item: abs(item[1]), reverse=True))
        sorted_gt_de_result_sig = gt_de_result_sig.sort_values(by="logfoldchanges", key=lambda x: abs(x), ascending=False)
        sorted_genes2gt_delta = dict(zip(sorted_gt_de_result_sig["gene"], sorted_gt_de_result_sig["logfoldchanges"]))

        # 1. Compute the DEG set overlap metrics.
        overall_deg_recall = overall_deg_overlap_at_N(
            sorted_genes2preds_delta,
            sorted_genes2gt_delta,
            n=top_N
        )
        upregulated_deg_recall = upregulated_deg_overlap_at_N(
            sorted_genes2preds_delta,
            sorted_genes2gt_delta,
            n=top_N
        )
        downregulated_deg_recall = downregulated_deg_overlap_at_N(
            sorted_genes2preds_delta,
            sorted_genes2gt_delta,
            n=top_N
        )

        # 2. Compute NDCG@top_N metrics.
        overall_NDCG = overall_ndcg_at_N(
            sorted_genes2preds_delta,
            sorted_genes2gt_delta,
            n=top_N
        )
        upregulated_NDCG = upregulated_ndcg_at_N(
            sorted_genes2preds_delta,
            sorted_genes2gt_delta,
            n=top_N
        )
        downregulated_NDCG = downregulated_ndcg_at_N(
            sorted_genes2preds_delta,
            sorted_genes2gt_delta,
            n=top_N
        )

        # Score all significant GT genes, independently of the top-N rankings above.
        logfc_results = logfc_metrics(sorted_genes2preds_delta, sorted_genes2gt_delta)
        logfc_spearman_corr = logfc_results["logfc_spearman"]
        direction_agreement = logfc_results["direction_agreement"]

        de_metrics_by_group[condition] = {
            "overall_deg_recall@top_N": float(overall_deg_recall),
            "upregulated_deg_recall@top_N": float(upregulated_deg_recall),
            "downregulated_deg_recall@top_N": float(downregulated_deg_recall),
            "overall_NDCG@top_N": float(overall_NDCG),
            "upregulated_NDCG@top_N": float(upregulated_NDCG),
            "downregulated_NDCG@top_N": float(downregulated_NDCG),
            "logfc_spearman": float(logfc_spearman_corr),
            "direction_agreement": float(direction_agreement),
        }

    return de_metrics_by_group

### ---- DEPRECATED ---- ###
def compute_differential_expression_metrics_by_group_fdr_gated(
    pred_groups: Dict[str, np.ndarray],
    gt_groups: Dict[str, np.ndarray],
    ctrl_adata: ad.AnnData,
    covariates: Dict[str, List[Any]] = {},
    fdr=0.05,
    debug: bool = False
):
    """
    Compute differential expression metrics for each condition, with both ground truth and predicted DE results filtered by FDR threshold.
    Note: this FDR-gating strategy for pred DE results is introduced in Arc Institute's State paper; 
    but this can be wrongly rewarding for mode-collapsing predictions like train-mean.

    Args:
        pred_groups (Dict[str, np.ndarray]): A dictionary mapping condition to predicted expression values.
        gt_groups (Dict[str, np.ndarray]): A dictionary mapping condition to ground truth expression values.
        ctrl_adata (ad.AnnData): Control AnnData object.
        covariates (Dict[str, List[Any]], optional): Dictionary mapping covariate names to lists of values for filtering control data. Defaults to {}.
        fdr (float, optional): False discovery rate threshold for identifying significant DE genes. Defaults to 0.05.

    Returns:
        Dict[str, Dict[str, float]]: A dictionary mapping condition to the following differential expression metrics:
            - `deg_overlap` 
            - `logfc_spearman`
            - `direction_agreement`
    """
    de_metrics_by_group = {}

    for condition in tqdm(pred_groups, desc="Computing differential expression metrics by group"):
        preds = pred_groups[condition]
        gts = gt_groups[condition]

        if preds.min() < 0:
            if debug:
                print(f"[Eval] Warning: Negative values found in predictions for condition '{condition}'. Minimum value: {preds.min()}. Clipping to zero.")
            preds = np.clip(preds, a_min=0, a_max=None)

        # 0. Compute differential expression results for the ground truth and predicted data.
        gt_de_result, gt_de_result_sig= get_de_results_by_condition(ctrl_adata, condition, fdr=fdr)
        gt_de_result_sig = gt_de_result_sig[gt_de_result_sig["gene"].isin(ctrl_adata.var_names)]
        
        if gt_de_result_sig.empty:
            if debug:
                print(f"[Eval] Warning: No significant DE genes found in ground truth for condition '{condition}'. Skip DEG metrics.")
            continue
        if preds.shape[0] <= 1:
            if debug:
                print(f"[warning] Not enough cells (num = {preds.shape[0]}) to perform differential expression analysis. Skipping DEG metrics.")
            continue
            
        pred_de_result, pred_de_result_sig = compute_DEG(preds, ctrl_adata, condition, covariates, fdr=fdr)

        # 1. Compute the overlap of differentially expressed genes.
        deg_overlap = deg_set_overlap(pred_de_result_sig, gt_de_result_sig)

        # Use all predicted effects for logFC metrics, even when overlap is FDR-gated.
        logfc_results = logfc_metrics(
            dict(zip(pred_de_result["gene"], pred_de_result["logfoldchanges"])),
            dict(zip(gt_de_result_sig["gene"], gt_de_result_sig["logfoldchanges"])),
        )
        logfc_spearman_corr = logfc_results["logfc_spearman"]
        direction_agreement = logfc_results["direction_agreement"]

        de_metrics_by_group[condition] = {
            "deg_overlap": float(deg_overlap),
            "logfc_spearman": float(logfc_spearman_corr),
            "direction_agreement": float(direction_agreement),
        }

    return de_metrics_by_group
### ---- DEPRECATED ---- ###

def condition_discrimination_score(
    preds_groups: Dict[str, np.ndarray],
    gt_groups: Dict[str, np.ndarray], 
    distance_measure: Literal["pseudo_bulk", "energy_distance", "sinkhorn"] = "pseudo_bulk",
    genes_names: Optional[List[str]] = None,
) -> float:
    """
    Compute the condition discrimination score for each condition.
    CDS = 1 - (n_closer + 0.5 * n_tied) / (T - 1), counting only incorrect conditions.
    Ties use exact distance equality.

    Args:
        preds_groups (Dict[str, np.ndarray]): A dictionary mapping condition to predicted expression values.
        gt_groups (Dict[str, np.ndarray]): A dictionary mapping condition to ground truth expression values.
        genes_names (Optional[List[str]]): Gene symbols in expression-column order. If provided,
            exclude each predicted condition's target genes from all comparisons for that condition.

    Returns:
        float: Mean condition discrimination score.
    """
    cds = {}
    
    conditions = list(preds_groups.keys())
    n = len(conditions)
    dists = np.zeros((n, n))
    if genes_names is not None:
        genes_names = np.asarray(genes_names)

    if distance_measure == "pseudo_bulk":
        pred_pseudobulks = np.stack([
            preds_groups[c].mean(axis=0)
            for c in conditions
        ])

        gt_pseudobulks = np.stack([
            gt_groups[c].mean(axis=0)
            for c in conditions
        ])

    for i, pred_cond in tqdm(enumerate(conditions), total=n):
        keep = slice(None)
        if genes_names is not None:
            condition = dict(part.split(":", 1) for part in pred_cond.split(";"))
            perturbed_genes = condition["perturbation"].split("+")
            keep = ~np.isin(genes_names, perturbed_genes)
            if not keep.any():
                raise ValueError(f"No genes remain after excluding {perturbed_genes}")

        # Use the same gene columns for every GT candidate in this row.
        if distance_measure == "pseudo_bulk":
            dists[i, :] = pairwise_distances(
                pred_pseudobulks[i:i+1, keep], # [1, n_genes_kept]
                gt_pseudobulks[:, keep], # [n_conditions, n_genes_kept]
                metric="euclidean",
            )[0] #[1, n_conditions] -> [n_conditions]

        elif distance_measure == "energy_distance":
            pred = preds_groups[pred_cond][:, keep]
            for j, gt_cond in enumerate(conditions):
                dists[i, j] = energy_distance(
                    pred,
                    gt_groups[gt_cond][:, keep],
                )

        else:
            raise NotImplementedError(f"Distance measure {distance_measure!r} is not implemented yet.")

    for idx, condition in enumerate(conditions):
        correct_dist = dists[idx, idx]
        other_dists = dists[idx, np.arange(n) != idx]

        n_closer = np.sum(other_dists < correct_dist)
        n_tied = np.sum(other_dists == correct_dist)

        cds[condition] = 1 - (n_closer + 0.5 * n_tied) / (n - 1)

    return float(np.mean(list(cds.values())))

def _compute_group_pairwise_distances(
        groups: Dict[str, np.ndarray], 
        distance_measure: Literal["pseudo_bulk", "energy_distance", "sinkhorn"] = "pseudo_bulk"
) -> np.ndarray:
    """
    Compute pairwise distances between groups based on the specified distance measure.

    Args:
        groups (Dict[str, np.ndarray]): A dictionary mapping condition to expression values.
        distance_measure (Literal["pseudo_bulk", "energy_distance", "sinkhorn"]): The distance measure to use.

    Returns:
        np.ndarray: An array of pairwise distances between groups, of shape (n * (n - 1) / 2,), where n is the number of groups.
    """
    
    # Group conditions
    conditions = list(groups.keys())
    n = len(conditions)

    # Compute pairwise distances
    if distance_measure == "pseudo_bulk":
        pred_pseudobulks = np.stack([
            groups[c].mean(axis=0)
            for c in conditions
        ])

        dists = pdist(pred_pseudobulks, metric="euclidean") # (n * (n - 1) / 2,)

    elif distance_measure == "energy_distance":
        dists = []
        for i in range(n):
            for j in range(i+1, n):                
                dists.append(energy_distance(
                    groups[conditions[i]],
                    groups[conditions[j]],
                ))
        dists = np.array(dists)

    return dists

def global_distance_spearman(
    pred_groups: Dict[str, np.ndarray], 
    gt_groups: Dict[str, np.ndarray],
    distance_measure: Literal["pseudo_bulk", "energy_distance", "sinkhorn"] = "pseudo_bulk"
) -> Tuple[float, float, float, float]:
    """
    Compute the Spearman correlation of global distances between predicted and ground truth expression values.

    Args:
        pred_groups (Dict[str, np.ndarray]): A dictionary mapping condition to predicted expression values.
        gt_groups (Dict[str, np.ndarray]): A dictionary mapping condition to ground truth expression values.

    Returns:
        Tuple[float, float, float, float]: Spearman correlation, Spearman p-value, Pearson correlation, and
         Pearson p-value of global distances between predicted and ground truth expression values.
    """

    pred_dists = _compute_group_pairwise_distances(pred_groups, distance_measure=distance_measure)
    gt_dists = _compute_group_pairwise_distances(gt_groups, distance_measure=distance_measure)

    # Compute Spearman correlation
    spearman_corr, spearman_pval = spearmanr(pred_dists, gt_dists)

    # Compute Pearson correlation
    pearson_corr, pearson_pval = pearsonr(pred_dists, gt_dists)

    return spearman_corr, spearman_pval, pearson_corr, pearson_pval

def local_neighborhood_precision(
    pred_groups: Dict[str, np.ndarray],
    gt_groups: Dict[str, np.ndarray],
    distance_measure: Literal["pseudo_bulk", "energy_distance", "sinkhorn"] = "pseudo_bulk",
    k: int = 5,
) -> float:
    """
    Compute the local neighborhood precision for predicted neighborhood based on the ground truth.
    AP@k(c) denotes the average precision at k for condition c.
    AP@k(c) := k / number of conditions in predicted neighborhood within the radius that include ALL k nearest neighbors in the ground truth space,
    aka the fraction of predicted neighbors within the radius that are relevant according to the ground truth.

    Args:
        pred_groups (`Dict[str, np.ndarray]`): A dictionary mapping condition to predicted expression values.
        gt_groups (`Dict[str, np.ndarray]`): A dictionary mapping condition to ground truth expression values.
        distance_measure (`Literal["pseudo_bulk", "energy_distance", "sinkhorn"]`, optional): Distance measure to use. Defaults to "pseudo_bulk".
        k (`int`, optional): Number of nearest neighbors to consider. Defaults to 5.

    Returns:
        float: Local neighborhood precision.
    """
    conditions = list(pred_groups.keys())
    n = len(conditions)

    pred_dists = _compute_group_pairwise_distances(pred_groups, distance_measure=distance_measure) 
    gt_dists = _compute_group_pairwise_distances(gt_groups, distance_measure=distance_measure)
    pred_dists = squareform(pred_dists)
    gt_dists = squareform(gt_dists)

    scores = []
    k = min(k, n - 1)  # Ensure k does not exceed the number of available neighbors
    for i, _ in enumerate(conditions):
        other_idx = np.arange(n) != i
        candidates = np.arange(n)[other_idx]

        # k closest conditions in GT space
        gt_neighbors = candidates[
            np.argsort(gt_dists[i, other_idx])[:k]
        ]

        # Where is the furthest of those GT neighbors in predicted condition space?
        radius = pred_dists[i, gt_neighbors].max()

        # How many predicted conditions are inside that radius?
        n_inside = np.sum(
            pred_dists[i, other_idx] <= radius
        )

        scores.append(k / n_inside)

    return float(np.mean(scores))

def compute_structure_metrics(
    pred_groups: Dict[str, np.ndarray],
    gt_groups: Dict[str, np.ndarray],
    distance_measure="pseudo_bulk",
    k=5,
    genes_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """
    Compute perturbation structure metrics for each condition.

    Args:
        pred_groups (Dict[str, np.ndarray]): A dictionary mapping condition to predicted expression values.
        gt_groups (Dict[str, np.ndarray]): A dictionary mapping condition to ground truth expression values.
        k (int, optional): Number of nearest neighbors to consider for mAP@k. Defaults to 5.
        genes_names (Optional[List[str]]): Gene symbols in expression-column order, used to exclude targets from CDS.

    Returns:
        Dict[str, float]: A dictionary mapping condition to the discrimination metric.
        - cds (float), [0,1]: Perturbation discrimination score for the condition.
        - global_distance_spearman (float), [-1,1]: Spearman correlation of global distances between predicted and ground truth expression values.
        - global_distance_spearman_pval (float): P-value of the Spearman correlation.
        - mAP@k (float): Mean average precision at k for the perturbation structure metric.
    """

    if distance_measure in ["energy_distance"]:
        # remove groups with less than 2 samples, as energy distance requires at least 2 samples to compute.
        pred_groups = {cond: group for cond, group in pred_groups.items() if group.shape[0] >= 2}
        gt_groups = {cond: group for cond, group in gt_groups.items() if group.shape[0] >= 2}
        if len(pred_groups) == 0 or len(gt_groups) == 0:
            raise ValueError("After filtering for groups with at least 2 samples, no valid groups remain.")

    cds = condition_discrimination_score(pred_groups, gt_groups, distance_measure=distance_measure, genes_names=genes_names)

    global_dist_results = global_distance_spearman(pred_groups, gt_groups, distance_measure=distance_measure)
    global_dist_spearman, global_dist_spearman_pval, global_dist_pearson, global_dist_pearson_pval = global_dist_results

    map_at_k = local_neighborhood_precision(pred_groups, gt_groups, distance_measure=distance_measure, k=k)

    return {
        "cds": float(cds),
        "global_distance_spearman": float(global_dist_spearman),
        "global_distance_spearman_pval": float(global_dist_spearman_pval),
        "global_distance_pearson": float(global_dist_pearson),
        "global_distance_pearson_pval": float(global_dist_pearson_pval),
        "mAP@k": float(map_at_k),  #!TODO: let's normalize it with the minimum achievable mAP@k for better interpretability.
    }


def compute_perturbation_metrics(
    preds: np.ndarray,
    gts: np.ndarray,
    perturbations: List[str],
    covariates: Dict[str, List[Any]],
    ctrl_adata: ad.AnnData,
    fdr=0.05,
    neighborhood_k=5,
    top_deg=20,
    debug: bool = False,
):
    pred_groups, gt_groups = _group_results_by_condition(
        preds,
        gts,
        perturbations,
        covariates,
    )

    # Remove control groups 
    pred_groups = {cond: group for cond, group in pred_groups.items() if "control" not in cond}
    gt_groups = {cond: group for cond, group in gt_groups.items() if "control" not in cond}

    if debug:
        for cond, group in pred_groups.items():
            print(f"[Eval] Condition: {cond}, shape of samples: {group.shape}\n")

    print(f"[Eval] Number of conditions: {len(pred_groups)}")

    print(f"[Eval] Computing expression fidelity metrics by group...")
    expression_metrics_by_group = compute_expression_fidelity_metrics_by_group(
        pred_groups,
        gt_groups,
        ctrl_adata,
        covariates=covariates,
        fdr=fdr,
        top_deg=top_deg,
        debug=debug
    )
    # Overall metrics averaged across conditions
    expression_metrics = {}
    for condition in expression_metrics_by_group:
        for k, v in expression_metrics_by_group[condition].items():
            if np.isnan(v):
                continue
            if k not in expression_metrics:
                expression_metrics[k] = []
            expression_metrics[k].append(v)
    for k in expression_metrics:
        print(f"[Eval] Averaging expression metric '{k}' across {len(expression_metrics[k])} conditions...")
        expression_metrics[k] = np.mean(expression_metrics[k])

    print(f"[Eval] Computing differential expression metrics by group...")
    de_metrics_by_group = compute_differential_expression_metrics_by_group(
        pred_groups,
        gt_groups,
        ctrl_adata,
        covariates=covariates,
        fdr=fdr,
        debug=debug,
    )
    # Overall DE metrics averaged across conditions
    de_metrics = {}
    for condition in de_metrics_by_group:
        for k, v in de_metrics_by_group[condition].items():
            if np.isnan(v):
                continue
            if k not in de_metrics:
                de_metrics[k] = []
            de_metrics[k].append(v)
    for k in de_metrics:
        print(f"[Eval] Averaging DE metric '{k}' across {len(de_metrics[k])} conditions...")
        de_metrics[k] = np.mean(de_metrics[k])

    print(f"[Eval] Computing perturbation discrimination metrics by group...")
    discrimination_metrics = compute_structure_metrics(
        pred_groups,
        gt_groups,
        distance_measure="energy_distance",
        k=neighborhood_k,
        genes_names=ctrl_adata.var["gene_symbol"].tolist(),
    )

    return {
        "expression": expression_metrics,
        "differential_expression": de_metrics,
        "perturbation_discrimination": discrimination_metrics,
    }

# Only compute 1 single perturbation metric for the given predictions and ground truths
# Used for training evaluation, for early stopping and saving the best model based on the metric.
def compute_single_perturbation_metric(
    preds: np.ndarray,
    gts: np.ndarray,
    perturbations: List[str],
    covariates: Dict[str, List[Any]],
    ctrl_adata: ad.AnnData,
    debug: bool = False,
    metric_category: str = "expression",
    metric_name: str = "pearson_delta_all_genes",
) -> Dict[str, Dict[str, float]]:
    """
    Compute a single perturbation metric for the given predictions and ground truths.
    This metric is intended for training evaluation, early stopping, and selecting the best model.

    Args:
        preds (np.ndarray): Predicted perturbation responses.
        gts (np.ndarray): Ground truth perturbation responses.
        perturbations (List[str]): List of perturbation conditions.
        covariates (Dict[str, List[Any]]): Covariates for the samples.
        ctrl_adata (ad.AnnData): Control AnnData object.
        fdr (float, optional): False discovery rate threshold. Defaults to 0.05.
        neighborhood_k (int, optional): Neighborhood size for structure metrics. Defaults to 5.
        top_deg (int, optional): Number of top differentially expressed genes to consider. Defaults to 100.
        debug (bool, optional): Whether to enable debug mode. Defaults to False.

    Returns:
        Dict[str, Dict[str, float]]: The computed perturbation metric organized by category and name.
    """
    if metric_category != "expression" or metric_name != "pearson_delta_all_genes":
        raise ValueError(f"Unsupported metric category '{metric_category}' or metric name '{metric_name}'.\
         Only 'expression' with 'pearson_delta_all_genes' is supported.")

    pred_groups, gt_groups = _group_results_by_condition(
        preds,
        gts,
        perturbations,
        covariates,
    )

    # Remove control groups 
    pred_groups = {cond: group for cond, group in pred_groups.items() if "control" not in cond}
    gt_groups = {cond: group for cond, group in gt_groups.items() if "control" not in cond}

    if debug:
        for cond, group in pred_groups.items():
            print(f"[Eval] Condition: {cond}, shape of samples: {group.shape}\n")

    print(f"[Eval] Number of conditions: {len(pred_groups)}")
    metric_by_group = []
    genes_name = ctrl_adata.var_names

    for condition in tqdm(pred_groups, desc="Computing expression fidelity metrics by group"):
        preds = pred_groups[condition]
        gts = gt_groups[condition]
        
        ctrl_adata_by_condition = get_ctrl_adata_by_covariates_in_condition(ctrl_adata, condition, covariates)

        ctrl_mean_by_condition = np.asarray(ctrl_adata_by_condition.X.mean(axis=0)).flatten()
        preds_delta = preds.mean(axis=0) - ctrl_mean_by_condition
        gts_delta = gts.mean(axis=0) - ctrl_mean_by_condition

        pearson_delta_all_genes = pearsonr(preds_delta, gts_delta)[0]
        metric_by_group.append(pearson_delta_all_genes)

    metric = {
        metric_category: {
            metric_name: np.mean(metric_by_group)
        }
    }

    return metric
