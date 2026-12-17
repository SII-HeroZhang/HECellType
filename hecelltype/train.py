"""Optional supervised training on explicitly split, pre-embedded fields."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .model import DEFAULTS, CellClassifier
from .predict import read_features


def annotations(path):
    a = pd.read_csv(path, dtype=str, keep_default_na=False)
    if a.cell_id.duplicated().any() or (a.cell_id == "").any():
        raise ValueError("Label files need one unique cell_id per row")
    return (
        a.set_index("cell_id")
        .label.str.strip()
        .replace(["", "__UNLABELED__", "nan", "NaN", "None"], np.nan)
        .dropna()
    )


def train(args):
    """One optimizer step per field. No model selection on test data."""
    torch.manual_seed(args.seed)
    df = pd.read_csv(args.manifest, dtype=str, keep_default_na=False)
    if (
        set(df.split) != {"train", "val"}
        or (df.group.str.strip() == "").any()
        or df.groupby("group").split.nunique().max() != 1
    ):
        raise ValueError("Require separate train/val groups; use patient IDs as group")
    root = Path(args.manifest).parent
    rows = {s: [] for s in ["train", "val"]}
    seen = set()
    for item in df.itertuples():
        fp = (root / item.features).resolve()
        if fp in seen:
            raise ValueError("Duplicated feature file")
        seen.add(fp)
        targets = annotations(root / item.labels)
        if targets.empty:
            raise ValueError(f"No labels for {fp.name}")
        rows[item.split].append((fp, targets))
    labels = sorted({label for _, t in rows["train"] for label in t})
    if len(labels) < 2:
        raise ValueError("Training needs at least two classes")
    mapping = {k: i for i, k in enumerate(labels)}

    def load(row):
        path, targets = row
        frame, x, coords = read_features(path)
        if (
            not targets.index.isin(frame.cell_id).all()
            or not targets.isin(labels).all()
        ):
            raise ValueError(f"Unmatched cell ID or unknown class in {path.name}")
        y = (
            frame.cell_id.map(targets)
            .map(mapping)
            .fillna(-100)
            .to_numpy(dtype=np.int64)
        )
        return (
            x.to(args.device),
            coords.to(args.device),
            torch.from_numpy(y).to(args.device),
        )

    for samples in rows.values():
        for row in samples:
            load(row)
    cfg = dict(
        DEFAULTS,
        fold_count=1,
        backbone="spatial_transformer",
        seed=args.seed,
        lr=args.lr,
    )
    model = CellClassifier(len(labels), cfg).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ckpt = args.out / "split0" / "checkpoints"
    ckpt.mkdir(parents=True)
    (ckpt.parent / "label_mapping.json").write_text(json.dumps(mapping, indent=2))
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        for i in torch.randperm(len(rows["train"])).tolist():
            x, coords, y = load(rows["train"][i])
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x, coords), y, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
        model.eval()
        matrix = np.zeros((len(labels), len(labels)), np.int64)
        with torch.no_grad():
            for row in rows["val"]:
                x, coords, y = load(row)
                keep = y != -100
                pred = model(x, coords).argmax(-1)
                np.add.at(matrix, (y[keep].cpu().numpy(), pred[keep].cpu().numpy()), 1)
        denom = matrix.sum(0) + matrix.sum(1)
        present = denom > 0
        score = (2 * matrix.diagonal()[present] / denom[present]).mean()
        if score > best:
            torch.save(model.state_dict(), ckpt / "best.pth")
            best = score
        print(f"Epoch {epoch + 1} | validation macro F1 {score:.4f} | best {best:.4f}")
