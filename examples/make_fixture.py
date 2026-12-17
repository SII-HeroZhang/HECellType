"""Create artificial RGB pixels and centre IDs for a weight-free I/O check."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

out = Path("runs/fixture")
out.mkdir(parents=True, exist_ok=False)
pixels = np.random.default_rng(7).integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
Image.fromarray(pixels).save(out / "input.png")
with (out / "centres.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["cell_id", "x", "y"])
    for index in range(16):
        writer.writerow(
            [f"test{index:02}", 64 + 128 * (index % 4), 64 + 128 * (index // 4)]
        )
