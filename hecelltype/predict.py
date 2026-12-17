"""Strict checkpoint loading and probability-level ensembling."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from .images import model_coords
from .model import CellClassifier, neighbors


def read_features(path, width=None):
    with h5py.File(path, "r") as f:
        if not f.attrs.get("complete", True) or "embeddings" not in f:
            raise ValueError("Missing or unfinished embeddings")
        features = f["embeddings"][:].astype(np.float32)
        # Historical HEST embeddings already use the model's rotated frame.
        historical = "xy" not in f and "coords" in f
        xy = f["coords" if historical else "xy"][:]
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("Expected a two-column coordinate array")
        if "coords_model_centered" in f:
            coords = f["coords_model_centered"][:]
        elif historical:
            coords = xy.astype(np.float32)
            coords -= coords.mean(axis=0)
        elif width is not None:
            coords = model_coords(xy, width)
        else:
            raise ValueError(
                "Legacy embeddings require --slide-width in level-zero pixels"
            )
        if (
            features.ndim != 2
            or xy.shape != (len(features), 2)
            or coords.shape != xy.shape
            or not all(np.isfinite(x).all() for x in (features, coords, xy))
        ):
            raise ValueError("Invalid feature dimensions or non-finite inputs")
        id_key = "cell_id" if "cell_id" in f else "barcodes"
        if id_key in f:
            ids = f[id_key].asstr()[:].reshape(-1)
            if len(ids) != len(xy) or len(set(ids)) != len(ids):
                raise ValueError("Expected one unique ID per centre")
        else:
            ids = np.arange(len(xy)).astype(str)
        frame = pd.DataFrame(
            {
                "array_id": f.attrs.get("array_id", Path(path).stem),
                "cell_id": ids,
                "coordinate_frame": "rotated" if historical else "level0",
                "x": xy[:, 0],
                "y": xy[:, 1],
            }
        )
        if "detection_p" in f:
            frame["detection_p"] = f["detection_p"][:]
    return frame, torch.from_numpy(features), torch.from_numpy(coords).float()


def load_ensemble(root, device):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    if cfg.get("backbone", "spatial_transformer") != "spatial_transformer":
        raise ValueError("Expected spatial_transformer")
    folds = sorted(
        p for p in root.glob("split[0-9]*") if p.is_dir() and p.name[5:].isdigit()
    )
    if not folds:
        raise ValueError(
            "Expected split0/label_mapping.json and split0/checkpoints/best.pth"
        )
    expected = cfg.get("fold_count", 4)
    if {p.name for p in folds} != {f"split{i}" for i in range(expected)}:
        raise ValueError(f"Expected {expected} consecutive folds starting at split0")
    models = []
    for fold in folds:
        mapping = json.loads((fold / "label_mapping.json").read_text())
        if not mapping or sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError(f"Invalid label mapping in {fold.name}")
        net = CellClassifier(len(mapping), cfg)
        weights = torch.load(
            fold / "checkpoints/best.pth", map_location="cpu", weights_only=True
        )
        net.load_state_dict(weights, strict=True)
        models.append((net.eval().to(device), mapping))
    return models


@torch.inference_mode()
def predict(features, coords, models, device, block=512):
    features, coords = features.to(device), coords.to(device)
    ids = neighbors(coords, models[0][0].k, block)
    labels = sorted({label for _, mapping in models for label in mapping})
    aligned = np.zeros((len(models), len(features), len(labels)), dtype=np.float32)
    for i, (net, mapping) in enumerate(models):
        if net.k != ids.size(1):
            raise ValueError("Inconsistent neighbour count")
        probs = net(features, coords, ids).softmax(-1).cpu().numpy()
        for label, j in mapping.items():
            aligned[i, :, labels.index(label)] = probs[:, j]
    mean = aligned.mean(0)
    if not np.isfinite(mean).all() or not np.allclose(mean.sum(1), 1, atol=1e-5):
        raise ValueError("Invalid posterior probabilities")
    return np.asarray(labels), mean, aligned.argmax(2)


def write_predictions(frame, labels, prob, votes, path):
    pred = prob.argmax(1)
    pmax = prob.max(1)
    agreement = (votes == pred[None]).mean(0)
    frame = frame.assign(
        prediction=labels[pred],
        pmax=pmax,
        agreement=agreement,
        review=(pmax < 0.5) | (agreement < 0.75),
    )
    for i, v in enumerate(votes):
        frame[f"fold_{i}"] = labels[v]
    for i, k in enumerate(labels):
        frame[f"p_{k}"] = prob[:, i]
    frame.to_csv(path, index=False)
