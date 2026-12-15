"""Chunk / resume / summary bookkeeping of data_analysis/autoattack_fullval_eval.py (no GPU, no AA)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PIL = pytest.importorskip("PIL.Image")
torch = pytest.importorskip("torch")

from data_analysis import autoattack_fullval_eval as fv  # noqa: E402

N_CLASSES, PER_CLASS = 3, 5  # 15 images


@pytest.fixture
def val_dir(tmp_path: Path) -> Path:
    root = tmp_path / "val"
    for c in range(N_CLASSES):
        d = root / f"n{c:08d}"
        d.mkdir(parents=True)
        for i in range(PER_CLASS):
            PIL.new("RGB", (10, 10), (c * 40, i * 20, 0)).save(d / f"img_{i}.png")
    return root


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "convnext_base_l2_4_init1"
    d.mkdir()
    (d / "last.pth.tar").write_bytes(b"")
    (d / "autoattack_sweep_results_last.csv").write_text("untouched\n")
    return d


def fake_load(_ckpt, _device):
    return torch.nn.Identity(), SimpleNamespace(input_size=8, crop_pct=1.0), "state_dict_ema"


class FakeAttack:
    """clean = every image; robust = images whose label is 0. Records each chunk's size."""

    def __init__(self, fail_after: int | None = None):
        self.calls: list[int] = []
        self.fail_after = fail_after

    def __call__(self, _model, loader, _adv, _device, _logger):
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("killed")
        n = robust = 0
        for _x, y in loader:
            n += y.numel()
            robust += int((y == 0).sum())
        self.calls.append(n)
        return n, n, robust


def args_for(model_dir: Path, val_dir: Path, *extra: str):
    return fv.parse_args([
        "--model-dir", str(model_dir), "--checkpoint-kind", "last", "--norm", "l2", "--eps-input", "4",
        "--model-name", "convnext_base_l2_4_init1", "--val-dir", str(val_dir), "--batch-size", "2",
        "--chunk-size", "4", "--num-workers", "0", "--device", "cpu",
        "--expect-images", str(N_CLASSES * PER_CLASS), "--expect-classes", str(N_CLASSES), *extra,
    ])


def test_chunk_ranges_cover_everything_once():
    assert fv.chunk_ranges(50000, 2500)[-1] == (47500, 50000)
    assert len(fv.chunk_ranges(50000, 2500)) == 20
    assert fv.chunk_ranges(15, 4) == [(0, 4), (4, 8), (8, 12), (12, 15)]


def test_full_run_writes_chunks_and_summary(model_dir, val_dir):
    attack = FakeAttack()
    row = fv.run(args_for(model_dir, val_dir), load=fake_load, attack=attack)
    assert attack.calls == [4, 4, 4, 3]
    assert row["num_images"] == 15 and row["robust_correct"] == PER_CLASS
    assert row["robust_acc"] == pytest.approx(100 / 3) and row["clean_acc"] == 100.0
    assert row["selection_json"] == fv.FULLVAL_SELECTION
    summary = list(csv.DictReader((model_dir / "autoattack_fullval_results_last.csv").open()))
    assert len(summary) == 1 and summary[0]["published_name"] == "convnext_base_l2_4_init1"
    chunks = list(csv.DictReader((model_dir / "autoattack_fullval_chunks_last.csv").open()))
    assert [int(r["chunk_id"]) for r in chunks] == [0, 1, 2, 3]
    assert [int(r["seed"]) for r in chunks] == [0, 1, 2, 3]
    # the 1024-image sweep CSV is never touched
    assert (model_dir / "autoattack_sweep_results_last.csv").read_text() == "untouched\n"


def test_resume_skips_done_chunks_and_summarises_only_when_complete(model_dir, val_dir):
    with pytest.raises(RuntimeError):
        fv.run(args_for(model_dir, val_dir), load=fake_load, attack=FakeAttack(fail_after=2))
    assert not (model_dir / "autoattack_fullval_results_last.csv").exists()

    partial = fv.run(args_for(model_dir, val_dir, "--max-chunks", "1"), load=fake_load, attack=FakeAttack())
    assert partial is None
    assert not (model_dir / "autoattack_fullval_results_last.csv").exists()

    attack = FakeAttack()
    row = fv.run(args_for(model_dir, val_dir), load=fake_load, attack=attack)
    assert attack.calls == [3]  # only the last chunk was left
    assert row["num_images"] == 15 and row["robust_correct"] == PER_CLASS
    chunks = list(csv.DictReader((model_dir / "autoattack_fullval_chunks_last.csv").open()))
    assert sorted(int(r["chunk_id"]) for r in chunks) == [0, 1, 2, 3]


def test_other_eps_does_not_reuse_chunks(model_dir, val_dir):
    fv.run(args_for(model_dir, val_dir), load=fake_load, attack=FakeAttack())
    attack = FakeAttack()
    args = args_for(model_dir, val_dir)
    args.eps_input = 2.0
    fv.run(args, load=fake_load, attack=attack)
    assert attack.calls == [4, 4, 4, 3]


def test_wrong_val_size_refuses(model_dir, val_dir):
    args = args_for(model_dir, val_dir)
    args.expect_images = 50000
    with pytest.raises(SystemExit):
        fv.run(args, load=fake_load, attack=FakeAttack())


def test_selection_check_writes_nothing(model_dir, val_dir):
    (model_dir / "autoattack_sweep_selection.json").write_text(json.dumps({"selected_indices": [0, 5, 10, 11]}))
    before = sorted(p.name for p in model_dir.iterdir())
    attack = FakeAttack()
    res = fv.run(args_for(model_dir, val_dir, "--indices-from-selection"), load=fake_load, attack=attack)
    assert attack.calls == [4] and res["n"] == 4 and res["robust_acc"] == 25.0
    assert sorted(p.name for p in model_dir.iterdir()) == before


def test_build_manifest_uses_side_dir_when_cluster_lacks_checkpoint(tmp_path):
    mount = tmp_path / "mount"
    present = mount / "projects/ares/results/models/convnext_base_l2_4_init1"
    present.mkdir(parents=True)
    (present / "last.pth.tar").write_bytes(b"")

    def entry(name, kind, fname, norm, eps):
        return {"model_name": name, "norm": norm, "eps": eps, "checkpoint_kind": kind,
                "checkpoint": f"/mnt/data4t/models/convnext_base/{name}/{fname}",
                "cluster_checkpoint": f"/home/ashtomer/projects/ares/results/models/{name}/{fname}"}

    zoo = tmp_path / "zoo.json"
    zoo.write_text(json.dumps({"models": [
        {"model_name": "convnext_base_baseline_init0", "norm": None, "eps": None},
        entry("convnext_base_l2_4_init1", "last", "last.pth.tar", "l2", 4),
        entry("convnext_base_l2_1_init0", "advbest", "model_best_adv.pth.tar", "l2", 1),
    ]}))
    rows = fv.build_manifest(zoo, tmp_path / "m.tsv", mount)
    assert [r["model_name"] for r in rows] == ["convnext_base_l2_4_init1", "convnext_base_l2_1_init0"]
    assert rows[0]["cluster_model_dir"] == "/home/ashtomer/projects/ares/results/models/convnext_base_l2_4_init1"
    assert rows[1]["cluster_model_dir"] == f"{fv.CLUSTER_SIDE_DIR}/convnext_base_l2_1_init0"
    assert fv.read_manifest(tmp_path / "m.tsv")[1]["checkpoint_file"] == "model_best_adv.pth.tar"
