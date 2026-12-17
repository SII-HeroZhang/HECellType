# HECellType 使用说明

从 H&E 图像预测每个细胞核对应的细胞类型。可选用 StarDist 自动定位细胞核，或导入已配准的 Xenium 细胞中心。整个流程不依赖组织亚型预测或基因表达生成。

## 安装与运行

推荐用 Python 3.11 的独立虚拟环境。在仓库根目录执行以下命令。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[encoder,segment,tiff,test]'
hecelltype run --image data/core.png --uni2 weights/uni2/pytorch_model.bin \
  --model weights/coarse --out runs/core --batch 64
```

需要自行提供 [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) 权重和已训练的细胞分类器目录。StarDist 默认首次调用时获取预训练核检测模型，离线运行可指定 `--stardist-dir`。仓库不包含任何真实样本或权重。

- 单个组织芯可以直接输入 RGB 图像。多芯 TIFF 请提供 `--rois data/arrays_meta.csv`，每行包含 `array_id,bbox_x0,bbox_y0,bbox_x1,bbox_y1`。框右侧和下侧为开区间。程序按框读取第 0 页的 RGB 像素，不自动识别 TMA 网格。
- 有已配准的中心时指定 `--centres data/centres.csv`，可省去分割依赖。坐标列是 `x,y`，多芯图另加 `array_id`，建议保留 `cell_id`。输入为原始 H&E 像素，左上角为原点。请勿直接使用以微米表示的 Xenium 坐标。原项目为 0.368324 µm/px，程序不会自动更换倍率。
- 每个细胞核对应一个 224 × 224 图块，允许重叠。程序按原模型约定逆时针旋转 90°，切片边界补白。UNI2-h 输出 1536 维向量。每个芯独立计算 8 个最近邻，需要至少 9 个位置。
- 输出 `centres.csv`、每芯一个 HDF5 特征文件和对应的 `*.predictions.csv`。默认按批提取特征，增加 `--save-patches` 可同时保存 RGB 图块。每次运行请指定新的输出目录。
- 预测表按类别名对齐各折概率后取平均，输出最高概率、每折预测和一致率。最高概率低于 0.5 或一致率低于 0.75 时标记复核。使用自动检测时，一行对应一个检测核。

## 分步使用

```bash
hecelltype detect --image data/core.png --out runs/detected
hecelltype patches --image data/core.png --centres runs/detected/centres.csv --out runs/patches
hecelltype embed --image data/core.png --centres runs/detected/centres.csv \
  --uni2 weights/uni2/pytorch_model.bin --out runs/features
hecelltype predict --features runs/features/field.h5 --model weights/coarse --out runs/pred
```

已有分类器的四个折分别放在 `split0` 到 `split3`，保留每折的 `label_mapping.json` 和 `checkpoints/best.pth`，模型根目录包含 `config.json`。历史单元的 HDF5 若只有 `xy` 和 `embeddings`，预测时需要补充 `--slide-width` 指定原图宽度。使用已旋转的 `coords` 和 `barcodes` 时，输出坐标仍在旋转后的坐标系。

[完整说明](README.md) 包含数据格式、训练方法及无权重测试。[验证记录](VALIDATION.md) 说明新旧实现的数值对照与限制。仅用于科研。
