"""Run AIDE-scale robustness evaluation for MSAF and selected baselines.

This benchmark-specific script applies JPEG compression, resizing, and Gaussian
noise to a folder-style test set, then evaluates either the official AIDE-style
model wrapper or any config/checkpoint model built through train.py. Each model
and perturbation pair becomes one CSV row, which feeds the robustness table and
post-processing discussion in the manuscript.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, "/root/autodl-tmp/AIproject/baseline_aide")

from src.utils.config import load_config
from src.utils.metrics import compute_metrics


PERTURBATIONS = {
    "clean": None,
    "jpeg70": ("jpeg", 70),
    "jpeg50": ("jpeg", 50),
    "resize0.5": ("resize", 0.5),
    "noise0.01": ("noise", 0.01),
    "noise0.05": ("noise", 0.05),
}


def apply_perturbation(img: Image.Image, kind):
    if kind is None:
        return img
    op, val = kind
    if op == "jpeg":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(val))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if op == "resize":
        w, h = img.size
        new = (max(int(w * val), 32), max(int(h * val), 32))
        return img.resize(new, Image.BICUBIC).resize((w, h), Image.BICUBIC)
    if op == "noise":
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = arr + np.random.normal(0, val, arr.shape).astype(np.float32)
        arr = np.clip(arr, 0, 1) * 255.0
        return Image.fromarray(arr.astype(np.uint8))
    return img


class PerturbedFolderDataset(Dataset):
    def __init__(self, root, perturbation, image_size=256, max_per_class=None,
                 generators=None, mode="msaf"):
        self.root = Path(root)
        self.perturbation = perturbation
        self.image_size = image_size
        self.mode = mode
        self.items = []
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        gens = generators if generators else [g.name for g in self.root.iterdir() if g.is_dir()]
        for g in sorted(gens):
            for cls, label in [("0_real", 0), ("1_fake", 1)]:
                cls_dir = self.root / g / cls
                if not cls_dir.is_dir():
                    continue
                files = sorted([f for f in cls_dir.iterdir() if f.suffix.lower() in exts])
                if max_per_class is not None:
                    files = files[:max_per_class]
                for f in files:
                    self.items.append((str(f), label, g))
        self.to_tensor = transforms.ToTensor()
        self.resize_norm = transforms.Compose([
            transforms.Resize([image_size, image_size]),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.full_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._dct = None

    def _get_dct(self):
        if self._dct is None:
            from data.dct import DCT_base_Rec_Module
            self._dct = DCT_base_Rec_Module()
        return self._dct

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label, gen = self.items[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (self.image_size, self.image_size))
        img = apply_perturbation(img, self.perturbation)
        if self.mode == "msaf":
            t = self.full_transform(img)
            return {"image": t, "label": torch.tensor(float(label)), "generator": gen, "path": path}
        x = self.to_tensor(img)
        dct = self._get_dct()
        try:
            xmn, xmx, xmn1, xmx1 = dct(x)
        except Exception:
            xmn = xmx = xmn1 = xmx1 = x
        x0 = self.resize_norm(x)
        s = torch.stack([self.resize_norm(xmn), self.resize_norm(xmx),
                         self.resize_norm(xmn1), self.resize_norm(xmx1), x0], dim=0)
        return {"image": s, "label": torch.tensor(float(label)), "generator": gen, "path": path}


@torch.no_grad()
def eval_one(model, loader, device, model_kind):
    logits_all, labels_all = [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        x = batch["image"].to(device)
        out = model(x)
        if model_kind == "aide":
            logits = (out[:, 1] - out[:, 0]).cpu().numpy()
        else:
            logits = out["logit"].squeeze(1).cpu().numpy()
        logits_all.append(logits)
        labels_all.append(batch["label"].numpy().astype(np.int64))
    return np.concatenate(logits_all), np.concatenate(labels_all)


def parse_model_spec(spec: str) -> dict[str, str]:
    parts = [p.strip() for p in spec.split("::")]
    if len(parts) < 3:
        raise ValueError(
            "Model spec format must be "
            "'NAME::aide::CHECKPOINT' or 'NAME::config::CONFIG::CHECKPOINT'"
        )
    name, kind = parts[0], parts[1].lower()
    if kind == "aide":
        if len(parts) != 3:
            raise ValueError("AIDE spec must be 'NAME::aide::CHECKPOINT'")
        return {"name": name, "kind": kind, "checkpoint": parts[2]}
    if kind == "config":
        if len(parts) != 4:
            raise ValueError("Config spec must be 'NAME::config::CONFIG::CHECKPOINT'")
        return {"name": name, "kind": kind, "config": parts[2], "checkpoint": parts[3]}
    raise ValueError(f"Unsupported model kind: {kind}")


def load_aide_model(checkpoint: str, args, device):
    import models.AIDE as AIDE

    model = AIDE.AIDE(resnet_path=args.aide_resnet_path, convnext_path=args.aide_convnext_path)
    ck = torch.load(checkpoint, map_location="cpu")
    sd = ck["model"] if "model" in ck else ck
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval(), (args.image_size or 256)


def load_config_model(config_path: str, checkpoint: str, device):
    from train import build_model

    cfg = load_config(config_path)
    model = build_model(cfg).to(device)
    ck = torch.load(checkpoint, map_location="cpu")
    sd = ck["model"] if "model" in ck else ck
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    image_size = int(cfg.get("data", {}).get("image_size", 256))
    if image_size <= 0:
        image_size = 256
    return model.eval(), image_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-per-class", type=int, default=200)
    parser.add_argument("--generators", nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--aide-checkpoint",
                        default="/root/autodl-tmp/AIproject/msaf_fsc_project/experiments/baseline_repro/aide_e0_full/checkpoint-best.pth")
    parser.add_argument("--aide-resnet-path",
                        default="/root/autodl-tmp/AIproject/msaf_fsc_project/pretrained_ckpts/resnet50.pth")
    parser.add_argument("--aide-convnext-path",
                        default="/root/autodl-tmp/AIproject/msaf_fsc_project/pretrained_ckpts/open_clip_pytorch_model.bin")
    parser.add_argument("--msaf-config",
                        default="/root/autodl-tmp/AIproject/msaf_fsc_project/configs/fusion/msaf_full_aide_scale.yaml")
    parser.add_argument("--msaf-checkpoint",
                        default="/root/autodl-tmp/AIproject/msaf_fsc_project/experiments/main_results/msaf_full_aide_scale/best.pth")
    parser.add_argument(
        "--model-spec",
        action="append",
        default=None,
        help="NAME::aide::CHECKPOINT or NAME::config::CONFIG::CHECKPOINT",
    )
    parser.add_argument("--skip-aide", action="store_true")
    parser.add_argument("--skip-msaf", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    model_specs: list[dict[str, str]] = []
    if args.model_spec:
        model_specs = [parse_model_spec(spec) for spec in args.model_spec]
    else:
        if not args.skip_aide:
            model_specs.append({"name": "AIDE", "kind": "aide", "checkpoint": args.aide_checkpoint})
        if not args.skip_msaf:
            model_specs.append(
                {
                    "name": "MSAF",
                    "kind": "config",
                    "config": args.msaf_config,
                    "checkpoint": args.msaf_checkpoint,
                }
            )

    for spec in model_specs:
        if spec["kind"] == "aide":
            model, image_size = load_aide_model(spec["checkpoint"], args, device)
            mode = "aide"
        else:
            model, image_size = load_config_model(spec["config"], spec["checkpoint"], device)
            mode = "msaf"
        for pname, ptuple in PERTURBATIONS.items():
            ds = PerturbedFolderDataset(
                args.root,
                ptuple,
                image_size,
                args.max_per_class,
                args.generators,
                mode=mode,
            )
            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
            )
            logits, labels = eval_one(model, loader, device, "aide" if mode == "aide" else "msaf")
            rec = compute_metrics(logits, labels).__dict__
            rec.update(model=spec["name"], perturbation=pname, n=len(labels))
            rows.append(rec)
            print(
                f"{spec['name']} {pname}: auc={rec['auc']:.4f} "
                f"acc={rec['acc']:.4f} ap={rec['ap']:.4f}"
            )
        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    cols = ["model", "perturbation", "n", "auc", "acc", "f1", "ap", "ece_binary", "brier"]
    df = df[[c for c in cols if c in df.columns]]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")
    print(df.to_string())


if __name__ == "__main__":
    main()
