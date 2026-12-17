"""Local UNI2-h checkpoint and streamed feature extraction."""

import h5py
import numpy as np
import torch


def uni2(path, device):
    import timm
    from timm.layers import SwiGLUPacked

    # Configuration of MahmoodLab/UNI2-h. No network access or implicit weights.
    args = {
        "img_size": 224,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }
    net = timm.create_model("vit_giant_patch14_224", pretrained=False, **args)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(weights.get("state_dict", weights), strict=True)
    return net.eval().requires_grad_(False).to(device)


def normalize(rgb, device):
    images = (
        torch.from_numpy(rgb)
        .to(device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
        .contiguous()
        / 255.0
    )
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (images - mean) / std


@torch.inference_mode()
def extract(path, table, coords, batches, net, device, amp=True, save_patches=False):
    with h5py.File(path, "w") as out:
        n = len(table)
        out.create_dataset("xy", data=table[["x", "y"]].to_numpy())
        out.create_dataset("coords_model_centered", data=coords)
        out.create_dataset(
            "cell_id", data=table.cell_id.to_list(), dtype=h5py.string_dtype()
        )
        out.attrs.update(
            array_id=table.array_id.iloc[0],
            rotation_ccw=90,
            patch_size=224,
            complete=False,
        )
        if "detection_p" in table:
            out["detection_p"] = table.detection_p.to_numpy()
        if save_patches:
            rgb = out.create_dataset(
                "patches",
                (n, 224, 224, 3),
                "u1",
                chunks=(1, 224, 224, 3),
                compression="lzf",
            )
        if net is not None:
            features = out.create_dataset(
                "embeddings", (n, 1536), "f4", compression="lzf"
            )
        offset = 0
        for batch in batches:
            end = offset + len(batch)
            if save_patches:
                rgb[offset:end] = batch
            if net is not None:
                with torch.autocast(
                    "cuda",
                    enabled=amp and torch.device(device).type == "cuda",
                    dtype=torch.float16,
                ):
                    feat = net(normalize(batch, device)).float().cpu().numpy()
                if feat.shape != (len(batch), 1536) or not np.isfinite(feat).all():
                    raise ValueError("Invalid UNI2-h output")
                features[offset:end] = feat
            offset = end
        if offset != n:
            raise ValueError("Patch count mismatch")
        out.attrs["complete"] = True
