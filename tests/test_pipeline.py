import json

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from hecelltype.cli import main
from hecelltype.images import fields, model_coords, owners, patches
from hecelltype.model import CellClassifier, neighbors
from hecelltype.predict import load_ensemble, predict, read_features

torch.set_num_threads(1)


def example(tmp_path):
    im = np.random.default_rng(135).integers(0, 256, (300, 356, 3), dtype=np.uint8)
    pts = np.array(
        [
            [0, 0],
            [355, 299],
            [130, 150],
            [166, 172],
            [40, 60],
            [123, 182],
            [55, 278],
            [254, 14],
            [163, 101],
            [79, 157],
        ]
    )
    Image.fromarray(im).save(tmp_path / "he.png")
    pd.DataFrame(
        {
            "x": pts[:, 0],
            "y": pts[:, 1],
            "cell_id": [f"{i:03d}" for i in range(len(pts))],
        }
    ).to_csv(tmp_path / "pts.csv", index=False)
    return im, pts


def test_crops(tmp_path):
    im, pts = example(tmp_path)
    main(
        [
            "patches",
            "--image",
            str(tmp_path / "he.png"),
            "--centres",
            str(tmp_path / "pts.csv"),
            "--out",
            str(tmp_path / "p"),
            "--batch",
            "3",
        ]
    )
    with h5py.File(tmp_path / "p/field.h5") as f:
        np.testing.assert_array_equal(f["xy"][:], pts)
        a = f["patches"][:]
        assert f.attrs["complete"] and f["cell_id"].asstr()[0] == "000"
        assert np.all(a[0, 112, :112] == 255)
        np.testing.assert_array_equal(a[:, 112, 112], im[pts[:, 1], pts[:, 0]])
        np.testing.assert_array_equal(a[2], np.rot90(im)[113:337, 38:262])
        np.testing.assert_allclose(
            f["coords_model_centered"][:], model_coords(pts, 356)
        )


def test_roi(tmp_path):
    im, pts = example(tmp_path)
    f = tmp_path / "r.csv"
    f.write_text(
        "array_id,bbox_x0,bbox_y0,bbox_x1,bbox_y1\nA,0,0,220,300\nB,130,0,356,300\n"
    )
    regions = fields(im.shape, f)
    assert owners(np.array([[131, 22], [216, 50]]), regions).tolist() == [0, 1]
    a = next(patches(im, next(regions.itertuples()), pts[2:4], 2))
    b = next(patches(im, next(fields(im.shape).itertuples()), pts[2:4], 2))
    np.testing.assert_array_equal(a, b)


def test_knn():
    coords = torch.rand(25, 2)
    d = torch.cdist(coords, coords)
    d.fill_diagonal_(torch.inf)
    assert torch.equal(neighbors(coords, 8, 3), d.argsort(1)[:, :8])
    with pytest.raises(ValueError):
        neighbors(coords[:8])


def test_ensemble(tmp_path):
    config = {"feature_dim": 6, "n_layers": 1}
    (tmp_path / "config.json").write_text(json.dumps(config))
    for i in range(4):
        base = tmp_path / f"split{i}"
        (base / "checkpoints").mkdir(parents=True)
        names = ["A", "B"] if i < 3 else ["C", "A"]
        (base / "label_mapping.json").write_text(json.dumps(dict(zip(names, range(2)))))
        model = CellClassifier(2, config)
        with torch.no_grad():
            model.head.output[-1].weight.zero_()
            model.head.output[-1].bias.copy_(torch.log(torch.tensor([0.8, 0.2])))
        torch.save(model.state_dict(), base / "checkpoints/best.pth")
    names, p, v = predict(
        torch.randn(11, 6), torch.rand(11, 2), load_ensemble(tmp_path, "cpu"), "cpu"
    )
    assert names.tolist() == ["A", "B", "C"]
    np.testing.assert_allclose(p[0], [0.65, 0.15, 0.2], atol=1e-6)
    assert v[:, 0].tolist() == [0, 0, 0, 2]


def test_train_and_run(tmp_path, monkeypatch):
    import hecelltype.encoder

    example(tmp_path)

    class Fake(torch.nn.Module):
        def forward(self, x):
            return x.mean((2, 3)).repeat(1, 512)

    monkeypatch.setattr(hecelltype.encoder, "uni2", lambda *args: Fake())
    common = [
        "--uni2",
        "mock.bin",
        "--image",
        str(tmp_path / "he.png"),
        "--centres",
        str(tmp_path / "pts.csv"),
        "--device",
        "cpu",
    ]
    for d in ["a", "b"]:
        main(["embed", *common, "--out", str(tmp_path / d)])
        df, x, _ = read_features(tmp_path / d / "field.h5")
        assert x.shape == (10, 1536)
        pd.DataFrame({"cell_id": df.cell_id, "label": ["a", "b"] * 5}).to_csv(
            tmp_path / d / "labels.csv", index=False
        )
    manifest = tmp_path / "train.csv"
    manifest.write_text(
        "features,labels,group,split\na/field.h5,a/labels.csv,p1,train\nb/field.h5,b/labels.csv,p2,val\n"
    )
    main(
        [
            "train",
            "--manifest",
            str(manifest),
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--out",
            str(tmp_path / "weights"),
        ]
    )
    args = ["--model", str(tmp_path / "weights"), "--out", str(tmp_path / "results")]
    main(["run", *common, *args])
    output = pd.read_csv(
        tmp_path / "results/field.predictions.csv", dtype={"cell_id": str}
    )
    assert list(output.cell_id) == list(df.cell_id)
    np.testing.assert_allclose(output.p_a + output.p_b, 1, atol=1e-6)
    with pytest.raises(SystemExit):
        main(["run", *common, *args])


def test_pyramid_reads_level_zero(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    pytest.importorskip("zarr")
    from hecelltype.images import slide

    im, _ = example(tmp_path)
    target = tmp_path / "levels.tiff"
    with tifffile.TiffWriter(target) as t:
        t.write(im, subifds=1, tile=(32, 32), photometric="rgb")
        t.write(im[::2, ::2], subfiletype=1, tile=(32, 32), photometric="rgb")
    with slide(target) as view:
        np.testing.assert_array_equal(view[0:200, 20:75], im[:200, 20:75])


def test_historical_barcodes(tmp_path):
    path = tmp_path / "old.h5"
    with h5py.File(path, "w") as f:
        f["embeddings"] = np.ones((10, 1536), dtype="f")
        f["coords"] = np.arange(20).reshape(10, 2)
        f["barcodes"] = np.array([[str(i)] for i in range(10)], dtype="S3")
    frame, _, coords = read_features(path)
    assert frame.cell_id[2] == "2" and frame.coordinate_frame[0] == "rotated"
    np.testing.assert_allclose(coords[0].numpy(), [-9, -9])


def test_train_rejects_group_overlap(tmp_path):
    manifest = tmp_path / "train.csv"
    manifest.write_text(
        "features,labels,group,split\na.h5,a.csv,same,train\nb.h5,b.csv,same,val\n"
    )
    with pytest.raises(ValueError, match="groups"):
        main(["train", "--manifest", str(manifest), "--out", str(tmp_path / "weights")])
