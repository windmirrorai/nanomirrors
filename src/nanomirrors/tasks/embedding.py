import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import numpy as np
import scanpy as sc
from tqdm import tqdm

from nanomirrors.data import CellDataset
from nanomirrors.auto import AutoModel, AutoInputEncoder
from nanomirrors.data.utils import add_gene_symbol_and_ensembl

DEFAULT_INPUT_URL = "https://datasets.cellxgene.cziscience.com/d6761a21-e226-434f-9370-fbcc7e549aa0.h5ad"

MODEL_CHOICES = ["scGPT_human",
                 "StateTransition",
                 "Geneformer-V2-104M",
                 "Geneformer-V1-10M"]

# TODO: maybe move this mapping.
MODEL2GENE_FORMAT = {
    "scGPT_human": "gene_symbol",
    "StateTransition": "gene_symbol",
    "Geneformer-V2-104M": "gene_ensembl",
    "Geneformer-V1-10M": "gene_ensembl"
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=False, help="Path to the local input .h5ad file.")
    parser.add_argument("--input_url", type=str, required=False, default=DEFAULT_INPUT_URL, help="URL to the input .h5ad file. Ignored if --input is provided.")
    parser.add_argument("--output", type=str, default="embeddings.npy", help="Path to save the output embeddings.")

    parser.add_argument("--batch_size", type=int, default=32, help="Batch size per process for processing the data.")

    parser.add_argument("--model", type=str, choices=MODEL_CHOICES, default="scGPT_human", help="Type of model to use for embedding.")
    parser.add_argument("--mode", type=str, choices=["cell", "gene"], default="cell", help="Mode of embedding: 'cell' for cell embeddings, 'gene' for gene embeddings.")
    
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch_size must be positive")

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    distributed = world_size > 1
    if distributed:
        if torch.cuda.is_available():
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        # Inference needs no gradient synchronization; only CPU results are gathered.
        dist.init_process_group("gloo", timeout=timedelta(hours=2))
        rank = dist.get_rank()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        rank = 0
    is_main = rank == 0

    '''
    Load the input data.
    '''
    if args.input:
        adata = sc.read(args.input)
    else:
        input_path = "downloaded_data/tmp.h5ad"
        if is_main:
            print(f"Downloading input data from {args.input_url}...")
            os.makedirs("downloaded_data", exist_ok=True)
            if os.path.exists(input_path):
                os.remove(input_path)
            adata = sc.read(input_path, backup_url=args.input_url)
        if distributed:
            dist.barrier()
        if not is_main:
            adata = sc.read(input_path)

    '''
    Ensure that both gene symbols and Ensembl IDs exist in the dataset.
    '''
    # import pdb; pdb.set_trace()
    organism = adata.uns.get("organism", "human")
    if organism.lower() == "homo sapiens":
        organism = "human"
    adata = add_gene_symbol_and_ensembl(adata, organism=organism)

    '''
    Dataset and dataloader preparation for embedding.
    '''
    if is_main:
        print(f"Embedding adata of shape {adata.shape}...")

    dataset = CellDataset(adata)
    if len(dataset) == 0:
        raise ValueError("No cells available for embedding inference.")
    # Assign whole batches without padding/duplicating cells, preserving batch composition.
    batch_starts = range(0, len(dataset), args.batch_size)[rank::world_size]
    batch_sampler = [range(start, min(start + args.batch_size, len(dataset)))
                     for start in batch_starts]
    try:
        num_workers = min(len(os.sched_getaffinity(0)) - 1, args.batch_size)
    except AttributeError:
        num_workers = min(os.cpu_count(), 0, args.batch_size)
    if distributed:
        num_workers //= world_size
    dataloader = torch.utils.data.DataLoader(dataset,
                                  batch_sampler=batch_sampler,
                                  num_workers=num_workers, 
                                  pin_memory=True)
    '''
    Run model specific input encoding and embedding inference.
    '''
    model = AutoModel.from_pretrained(args.model)
    model.eval()
    model.to(device)
    if device.type == "cuda":
        model = torch.compile(model)

    gene_format = MODEL2GENE_FORMAT.get(args.model, "gene_symbol")
    input_encoder = AutoInputEncoder.from_pretrained(args.model,
                                                     gene_names=adata.var[gene_format].tolist())


    amp_dtype = (
        torch.bfloat16
        if device.type == "cpu"
        or (
            device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        else torch.float16
    )
    if is_main:
        print("Running embedding inference...")
    embeddings = []
    with torch.no_grad(), torch.amp.autocast(
            device_type=device.type, 
            dtype=amp_dtype,
            enabled=device.type == "cuda"):
        for i, batch in tqdm(enumerate(dataloader), desc="Running embedding inference", total=len(dataloader), disable=not is_main):
            inputs = input_encoder.encode(batch)
            for k, v in inputs.items():
                if isinstance(v, np.ndarray):
                    inputs[k] = torch.from_numpy(v).to(device)
                elif isinstance(v, torch.Tensor):
                    inputs[k] = v.to(device)

            if args.mode == "cell":
                embeds = model.encode_cell(**inputs)
            elif args.mode == "gene":
                embeds = model.encode_gene(**inputs)
            embeddings.append((batch_starts[i], embeds.float().cpu()))

    if distributed:
        gathered = [None] * world_size if is_main else None
        dist.gather_object(embeddings, object_gather_list=gathered, dst=0)
    else:
        gathered = [embeddings]

    if is_main:
        batches = sorted((batch for rank_batches in gathered for batch in rank_batches),
                         key=lambda batch: batch[0])
        embeddings = [batch for _, batch in batches]
        if args.mode == "gene":
            # Token lengths can differ between batches and ranks.
            max_length = max(batch.size(1) for batch in embeddings)
            embeddings = [torch.nn.functional.pad(batch, (0, 0, 0, max_length - batch.size(1)))
                          for batch in embeddings]
        embeddings = torch.cat(embeddings, dim=0)
        # Keep added padding at zero when normalizing.
        if args.mode == "gene":
            embeddings = embeddings / torch.linalg.norm(embeddings, dim=-1, keepdim=True).clamp_min(1e-12)
        else:
            embeddings = embeddings / torch.linalg.norm(embeddings, dim=-1, keepdim=True)

        np.save(args.output, embeddings.numpy())
        print(f"Saved embeddings to {args.output}")

        if args.mode == "cell":
            print(f"Done. Cell embeddings of shape {embeddings.shape}")
        elif args.mode == "gene":
            print(f"Done. Gene embeddings of shape {embeddings.shape}")

    if distributed:
        dist.destroy_process_group()
