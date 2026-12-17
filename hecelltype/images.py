"""Level-zero RGB access, nucleus detection, and cell-centred crops."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


@contextmanager
def slide(path):
    """Use region reads for RGB TIFFs. PNG/JPEG inputs should be small fields."""
    if Path(path).suffix.lower() in {".tif", ".tiff"}:
        import tifffile
        import zarr

        with tifffile.TiffFile(path) as tif:
            store = tif.pages[0].aszarr()
            try:
                img = zarr.open(store, mode="r")
                if len(img.shape) != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
                    raise ValueError("Expected a level-zero uint8 RGB TIFF (Y,X,C)")
                yield img
            finally:
                store.close()
    else:
        with Image.open(path) as src:
            yield np.asarray(src.convert("RGB"))


BBOX = ["bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1"]


def fields(shape, path=None):
    height, width = shape[:2]
    if path is None:
        return pd.DataFrame(
            [["field", 0, 0, width, height, width / 2, height / 2]],
            columns=["array_id", *BBOX, "centroid_x", "centroid_y"],
        )
    frame = pd.read_csv(path, dtype={"array_id": str}, keep_default_na=False)
    if (
        frame.empty
        or not frame.array_id.str.fullmatch("[A-Za-z0-9_-]+").all()
        or frame.array_id.duplicated().any()
    ):
        raise ValueError(
            "Use unique alphanumeric array_id values, with optional _ or -"
        )
    vals = frame[BBOX].to_numpy(float)
    x0, y0, x1, y1 = vals.T
    if not (
        np.array_equal(vals, np.rint(vals))
        and (
            (x0 >= 0)
            & (y0 >= 0)
            & (x1 <= width)
            & (y1 <= height)
            & (x0 < x1)
            & (y0 < y1)
        ).all()
    ):
        raise ValueError("Invalid ROI bounds")
    frame[BBOX] = vals.astype(int)
    for col, centres in [("centroid_x", (x0 + x1) / 2), ("centroid_y", (y0 + y1) / 2)]:
        if col not in frame:
            frame[col] = centres
        if not np.isfinite(frame[col].to_numpy(float)).all():
            raise ValueError("Invalid centroid")
    return frame


def owners(xy, fields):
    """Assign detections in overlapping boxes to the nearest eligible centroid."""
    distance = np.full(len(xy), np.inf)
    owner = np.full(len(xy), -1)
    for i, r in enumerate(fields.itertuples()):
        valid = ((xy >= [r.bbox_x0, r.bbox_y0]) & (xy < [r.bbox_x1, r.bbox_y1])).all(1)
        d = ((xy - [r.centroid_x, r.centroid_y]) ** 2).sum(1)
        take = valid & (d < distance)
        distance[take] = d[take]
        owner[take] = i
    return owner


def read_centres(path, rois):
    table = pd.read_csv(
        path, dtype={"cell_id": str, "array_id": str}, keep_default_na=False
    )
    if "array_id" not in table and len(rois) == 1:
        table["array_id"] = rois.array_id.iloc[0]
    if "cell_id" not in table:
        table["cell_id"] = np.arange(len(table)).astype(str)
    if not {"array_id", "x", "y"} <= set(table):
        raise ValueError("Expected x,y and array_id for multiple ROIs")
    if table.duplicated(["array_id", "cell_id"]).any() or (table.cell_id == "").any():
        raise ValueError("Expected nonempty, unique cell_id within each ROI")
    if not set(table.array_id) <= set(rois.array_id):
        raise ValueError("Unknown array_id")
    table[["x", "y"]] = table[["x", "y"]].astype(float)
    for r in rois.itertuples():
        pts = table.loc[table.array_id == r.array_id, ["x", "y"]].to_numpy()
        if (
            not len(pts)
            or not (
                (pts >= [r.bbox_x0, r.bbox_y0]) & (pts < [r.bbox_x1, r.bbox_y1])
            ).all()
        ):
            raise ValueError(f"Empty or out-of-ROI coordinates for {r.array_id}")
    return table


def detect(img, rois, tiles=8, model_dir=None):
    """Detect independently per field on the original, unrotated RGB image."""
    import tensorflow as tf
    from csbdeep.utils import normalize
    from stardist.models import StarDist2D

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    if model_dir:
        path = Path(model_dir)
        model = StarDist2D(None, name=path.name, basedir=str(path.parent))
    else:
        model = StarDist2D.from_pretrained("2D_versatile_he")
    frames = []
    for i, r in enumerate(rois.itertuples()):
        rgb = np.asarray(img[r.bbox_y0 : r.bbox_y1, r.bbox_x0 : r.bbox_x1])
        norm = normalize(rgb, 1, 99.8, axis=(0, 1))
        tile_shape = tuple(min(tiles, max(1, n // 128)) for n in rgb.shape[:2]) + (1,)
        _, details = model.predict_instances(
            norm, n_tiles=tile_shape, show_tile_progress=False, verbose=False
        )
        xy = details["points"][:, ::-1].astype("float32") + np.array(
            [r.bbox_x0, r.bbox_y0], np.float32
        )
        keep = owners(xy, rois) == i
        if not keep.any():
            raise ValueError(f"No nuclei in {r.array_id}")
        frames.append(
            pd.DataFrame(
                {
                    "array_id": r.array_id,
                    "cell_id": np.arange(keep.sum()).astype(str),
                    "x": xy[keep, 0],
                    "y": xy[keep, 1],
                    "detection_p": details["prob"][keep],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def model_coords(xy, width):
    rotated = np.rint(np.column_stack((xy[:, 1], width - 1 - xy[:, 0]))).astype(
        np.float32
    )
    return rotated - rotated.mean(0)


def patches(img, roi, xy, batch_size):
    """Rotate padded ROI first, preserving the even-width crop convention."""
    h, w = img.shape[:2]
    left = max(0, roi.bbox_x0 - 114)
    top = max(0, roi.bbox_y0 - 114)
    right = min(w, roi.bbox_x1 + 114)
    bottom = min(h, roi.bbox_y1 + 114)
    view = np.rot90(np.asarray(img[top:bottom, left:right]))
    for start in range(0, len(xy), batch_size):
        points = xy[start : start + batch_size]
        batch = np.full((len(points), 224, 224, 3), 255, np.uint8)
        for patch, (x, y) in zip(batch, points):
            cx, cy = round(float(y) - top), round(right - 1 - float(x))
            u, v = cx - 112, cy - 112
            x0, y0 = max(0, u), max(0, v)
            x1, y1 = min(u + 224, view.shape[1]), min(v + 224, view.shape[0])
            patch[y0 - v : y1 - v, x0 - u : x1 - u] = view[y0:y1, x0:x1]
        yield batch
