# HECellType

Predict one cell-type label per nucleus in a haematoxylin and eosin (H&E) image. The pipeline accepts detected nuclei or supplied coordinates and writes per-cell predictions in image space. It can also be used just to extract cell-centred patches or UNI2-h features.

[中文使用说明](README.zh-CN.md) · [Model and verification notes](VALIDATION.md)

```text
H&E image + optional core boxes
    ├── StarDist nuclei or registered centres (x, y)
    └── 224 × 224 RGB crops centred on those positions
          → frozen UNI2-h → 1,536 features per centre
          → spatial attention over eight neighbours in the same field
          → align class names across folds → mean probabilities → CSV
```

## Install

Python 3.11 is recommended for the complete pipeline. Use a dedicated environment. For GPU inference, install a matching pair of PyTorch and torchvision builds for your CUDA environment first.

```bash
git clone https://github.com/SII-HeroZhang/HECellType.git
cd HECellType
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[encoder,segment,tiff,test]'
hecelltype --help
```

Install only `.[encoder,tiff]` if you supply coordinates. The base package handles existing embeddings and small RGB crops. The optional StarDist stack targets TensorFlow 2.15 and Python 3.10/3.11. If TensorFlow and PyTorch compete for GPU memory, run detection as a separate process.

**Weights are separate.** Obtain [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) under its access terms and pass its local PyTorch checkpoint. Supply a compatible trained cell classifier or train one below. Automatic detection uses the public [StarDist](https://github.com/stardist/stardist) model `2D_versatile_he` and may download it on first use. For offline use pass `--stardist-dir` pointing at a directory containing `config.json`, `thresholds.json` and `weights_best.h5`. Load only trusted checkpoints. No patient data, credentials or model binaries are included.

## Run on one core

```bash
hecelltype run --image data/core.png \
  --uni2 weights/uni2/pytorch_model.bin --model weights/coarse \
  --out runs/core --batch 64
```

A small RGB PNG or JPEG is treated as one field. For a large RGB TIFF, supply a CSV of core boxes using `--rois data/arrays_meta.csv`. Page 0 must be the full-resolution, 8-bit RGB image. The pipeline reads one ROI with margin into memory. It does not discover a TMA grid automatically. Avoid treating a whole slide as one neighbourhood. Each field must have at least nine centres for 8-NN inference. Use a **new** output directory on each invocation.

With known centres, skip StarDist entirely. An example for a multi-core TIFF follows.

```bash
hecelltype run --image data/slide.tiff --rois data/arrays_meta.csv \
  --centres data/centres.csv --uni2 weights/uni2/pytorch_model.bin \
  --model weights/coarse --out runs/slide --save-patches
```

Coordinates use original level-zero pixels, origin at top left, x rightward, y downward. Transform Xenium positions into this H&E frame before running. Use the native, unrotated image. The project used **0.368324 µm/px**. No automatic rescaling is applied. Pixel scale, orientation and stain changes may alter predictions.

| File | Required columns | Optional columns |
|---|---|---|
| ROI CSV | `array_id,bbox_x0,bbox_y0,bbox_x1,bbox_y1` | `centroid_x,centroid_y` for overlapping boxes |
| Centres CSV | `x,y` and `array_id` for multiple ROIs | unique `cell_id` in each field |

Box upper bounds are exclusive. Use simple alphanumeric ROI IDs with underscores or hyphens. In overlaps, automatically detected centres go to the nearest eligible ROI centroid, defaulting to the box midpoint. Supplied coordinates retain their explicit ROI assignment. Use the same core boxes for detection and embedding.

## Run stages independently

```bash
hecelltype detect --image data/core.png --out runs/detection
hecelltype patches --image data/core.png --centres runs/detection/centres.csv --out runs/crops
hecelltype embed --image data/core.png --centres runs/detection/centres.csv \
  --uni2 weights/uni2/pytorch_model.bin --out runs/features
hecelltype predict --features runs/features/field.h5 --model weights/coarse --out runs/calls
```

The `patches` command is optional. `embed` streams crops directly from the image. For cached, legacy HDF5 with `xy` and `embeddings`, pass the original `--slide-width` to `predict`. Historical HEST-style input with `coords`, `embeddings` and optional string `barcodes` is also supported for a single field with already rotated coordinates. Use one file per neighbourhood. Multiple files after `--features` need distinct stems.

- `centres.csv` retains input coordinates and cell IDs. If omitted, IDs are generated.
- `<array_id>.h5` stores `xy`, `cell_id`, `coords_model_centered` and, for embedding runs, float32 `embeddings`. Optional `patches` use uint8 NHWC. Use `--save-patches` only when needed to limit disk usage.
- `<array_id>.predictions.csv` includes coordinates, coordinate frame, predicted class, each class probability, per-fold calls, maximum probability and agreement with the ensemble. Review flags use maximum probability below 0.50 or agreement below 0.75. In a single model agreement is always 1.

## Classifier layout

```text
weights/coarse/
├── config.json
├── split0/
│   ├── label_mapping.json
│   └── checkpoints/best.pth
└── split1/ ... split3/
```

Each mapping is a JSON object from label to contiguous zero-based output index. The state dict is loaded strictly. The expected number of folds defaults to four. A model trained by the optional trainer writes `fold_count=1`. Missing classes in an individual fold contribute zero probability to that fold before averaging. Use class names from the checkpoint bundle, including any class absent in a particular evaluation set.

## Train on labelled embeddings

This optional trainer fits one model to your own pre-split fields. It uses Adam, masked cross-entropy and gradient clipping. Each update uses one entire field. Validation macro F1 selects the best checkpoint. Use separate, untouched test groups for evaluation. This is a portable training recipe, not a reproduction of the original sampled four-fold training schedule.

Create a manifest with paths relative to its own location. Give all fields from one patient the same group. The program rejects a group used for both splits.

```csv
features,labels,group,split
field_a.h5,labels_a.csv,group_a,train
field_b.h5,labels_b.csv,group_b,val
```

Each label CSV has `cell_id,label`. Match the feature file IDs exactly. Missing labels are ignored in the loss and remain in the graph. Class names are derived from training annotations.

```bash
hecelltype train --manifest data/train.csv --epochs 100 --out runs/new_model
hecelltype predict --features data/held_out.h5 --model runs/new_model --out runs/held_out
```

## Check the installation without data or weights

```bash
python examples/make_fixture.py
hecelltype patches --image runs/fixture/input.png --centres runs/fixture/centres.csv --out runs/patch_check
python -m pytest -q
```

The fixture contains artificial pixels and tests data handling only. For research use. Validate performance and detection quality on your own cohort before drawing biological conclusions.
