import io
import json
from pathlib import Path

import pyarrow as pa
import pytest
import yaml
from PIL import Image
from streamlit.testing.v1 import AppTest

from fededge import vision
from fededge.ablation import ablate
from fededge.artifacts import discover, read_statistics
from fededge.config import load_config

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("dataset", ["cifar10", "femnist"])
def test_study_offline(tmp_path, monkeypatch, dataset):
    monkeypatch.chdir(tmp_path)
    rgb = dataset == "cifar10"
    buf = io.BytesIO()
    Image.new("RGB" if rgb else "L", (32, 32) if rgb else (28, 28)).save(
        buf, format="PNG"
    )

    def fixture(ds, split, root):
        assert ds == dataset
        images = [{"bytes": buf.getvalue()}] * 160
        if rgb:
            return pa.table({"img": images, "label": [1] * 160})
        assert split == "train"
        return pa.table(
            {
                "image": images,
                "character": [2] * 160,
                "writer_id": [str(i // 10) for i in range(160)],
            }
        )

    monkeypatch.setattr(vision, "table", fixture)
    monkeypatch.setattr(vision, "prepare", lambda ds, download: None)
    base = load_config(ROOT / f"configs/{dataset}.yaml").model_dump()
    base.update(train_size=48, public_size=12, rounds=2, local_epochs=1)
    if rgb:
        base.update(partition="dirichlet", alpha=0.1)
    Path("base.yaml").write_text(yaml.safe_dump(base))
    path = Path("study.yaml")
    path.write_text(
        "base: base.yaml\nseeds: [42,43]\narms:\n  reference: {}\n  dense: {fraction: 1.0}\n"
    )
    folder = Path("runs/demo")
    assert ablate(path, folder)["runs"] == 4
    stats = read_statistics(folder / "ablation.csv")
    assert any(row["metric"] == "test_accuracy" and row["n"] for row in stats)
    runs, skipped = discover(Path("runs"))
    assert len(runs) == 4 and skipped == 0
    manifest = json.loads((folder / "001-reference/manifest.json").read_text())
    assert manifest["source_sha256"] == vision.HASHES[
        dataset
    ] and "writer_id" not in str(manifest)
    app = AppTest.from_file(str(ROOT / "src/fededge/dashboard.py")).run(timeout=30)
    assert not app.exception and any(s.label == "Study metric" for s in app.selectbox)
    with pytest.raises(ValueError, match="already exists"):
        ablate(path, folder)


@pytest.mark.parametrize("seeds,arm", [("[1,1]", "{gamma: 0.0}"), ("[1,2]", "{}")])
def test_reject_duplicate_studies(tmp_path, seeds, arm):
    path = tmp_path / "study.yaml"
    path.write_text(
        f"base: {(ROOT / 'configs/oracle.yaml').as_posix()}\nseeds: {seeds}\narms:\n  reference: {{}}\n  other: {arm}\n"
    )
    with pytest.raises(ValueError, match="unique|distinct"):
        ablate(path, tmp_path / "out")
    assert not (tmp_path / "out").exists()
