"""Extract frozen branch embeddings for cross-dataset FSC experiments.

The script runs a trained MSAF checkpoint over an external dataset and
saves semantic, local, and spectral embeddings together with fused logits,
labels, and generator names. The resulting .npz files decouple expensive model
inference from calibration sweeps, allowing the true three-branch FSC protocol
to be repeated over many K values and random support draws.
"""

from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, "/root/autodl-tmp/AIproject/msaf_fsc_project")
from src.datasets.folder_dataset import FolderTwoLevelDataset
from src.utils.config import load_config
from train import build_model


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--max-per-class", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    args = ap.parse_args()

    cfg = load_config(args.config)
    image_size = args.image_size or cfg["data"]["image_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt["model"] if "model" in ckpt else ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()

    ds = FolderTwoLevelDataset(args.root, image_size=image_size, max_per_class=args.max_per_class)
    print(f"dataset size: {len(ds)}")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    sem_all, loc_all, spec_all, logit_all, label_all, gen_all = [], [], [], [], [], []
    for batch in tqdm(loader, desc="extract", leave=False):
        images = batch["image"].to(device)
        out = model(images)
        sem_all.append(out["semantic_embedding"].cpu().numpy().astype(np.float16))
        loc_all.append(out["local_embedding"].cpu().numpy().astype(np.float16))
        spec_all.append(out["spectral_embedding"].cpu().numpy().astype(np.float16))
        logit_all.append(out["logit"].squeeze(1).cpu().numpy().astype(np.float32))
        label_all.append(batch["label"].numpy().astype(np.int64))
        gen_all.extend(batch["generator"])

    np.savez_compressed(
        args.output,
        sem=np.concatenate(sem_all),
        loc=np.concatenate(loc_all),
        spec=np.concatenate(spec_all),
        logit=np.concatenate(logit_all),
        label=np.concatenate(label_all),
        generator=np.array(gen_all),
    )
    arr = np.load(args.output, allow_pickle=True)
    print(f"saved {args.output}: sem{arr['sem'].shape} loc{arr['loc'].shape} spec{arr['spec'].shape} N={len(arr['label'])}")


if __name__ == "__main__":
    main()
