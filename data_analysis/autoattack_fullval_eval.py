#!/usr/bin/env python3
"""AutoAttack (standard) on the FULL 50k ImageNet val set, at one (norm, eps), for one checkpoint.

The sweep engine (``autoattack_array_eval.py``) attacks a fixed 1024-image subset and keys its CSVs
by (norm, eps), so a 50k row written there would overwrite the 1024 row. This driver reuses the
engine's model loading, transform and attack helpers, but:

* evaluates every val image, in the ImageFolder's natural (sorted) order, in fixed-size chunks;
* appends one row per finished chunk to ``autoattack_fullval_chunks[_<kind>].csv`` and skips
  chunks already there, so a job killed at the time limit resumes where it stopped. Each chunk
  reseeds with ``seed + chunk_id``, so a resumed run gives the same number as an uninterrupted one;
* once every chunk is present, upserts one summary row (the sweep CSV's schema, num_images=50000,
  ``selection_json=full_val_sorted``) into ``autoattack_fullval_results[_<kind>].csv``.

Neither file matches ``autoattack_sweep_results*.csv``, so aa_sweep's census and reopen_eval
never see them.

``--indices-from-selection`` is the equivalence check: attack exactly the model's 1024-image
``autoattack_sweep_selection.json`` (same order, same seed handling as the engine) and only log the
result, so it can be compared with the stored sweep row. It writes nothing to the model dir.

Botero-side helpers (no GPU): ``--build-manifest`` writes the Exp 6 job manifest from the contstim
zoo JSON; ``--collect`` reads the results back through ~/slurm_mount and tabulates 50k vs 1024.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CHUNKS_CSV = "autoattack_fullval_chunks.csv"
RESULTS_CSV = "autoattack_fullval_results.csv"
FULLVAL_SELECTION = "full_val_sorted"
RUN_ID = "autoattack_fullval_v1_raw224_sortedval_chunked"
DEFAULT_CHUNK_SIZE = 2500
DEFAULT_EXPECT_IMAGES = 50000
DEFAULT_EXPECT_CLASSES = 1000

MANIFEST_DIR = PROJECT_ROOT / "data_analysis" / "fullval"
MANIFEST_TSV = MANIFEST_DIR / "exp6_manifest.tsv"
COLLECT_CSV = MANIFEST_DIR / "exp6_fullval_results.csv"
EXP6_JSON = Path.home() / "Documents/epsilon_bounded_contstim/model_zoo/models_exp6_22.json"
CLUSTER_HOME = "/home/ashtomer"
SLURM_MOUNT = Path.home() / "slurm_mount"
CLUSTER_SIDE_DIR = f"{CLUSTER_HOME}/projects/ares/results/fullval_inputs"
MANIFEST_FIELDS = ("model_name", "cluster_model_dir", "botero_model_dir", "kind", "checkpoint_file", "norm", "eps")

CHUNK_FIELDS = (
    "run_id", "timestamp", "model_name", "checkpoint_kind", "checkpoint_path", "attack_norm",
    "epsilon_input", "epsilon_eval", "chunk_size", "chunk_id", "start", "end", "n", "clean_correct",
    "robust_correct", "batch_size", "seed", "seconds", "host",
)


def kind_csv(name: str, kind: str) -> str:
    from data_analysis.autoattack_array_eval import output_csv_for_checkpoint_kind

    return output_csv_for_checkpoint_kind(name, kind)


def chunk_ranges(total: int, chunk_size: int) -> list[tuple[int, int]]:
    return [(s, min(s + chunk_size, total)) for s in range(0, total, chunk_size)]


def _same(a: object, b: object) -> bool:
    try:
        return math.isclose(float(a), float(b))
    except (TypeError, ValueError):
        return str(a) == str(b)


def done_chunks(chunks_csv: Path, checkpoint_path: Path, norm: str, eps_input: float, chunk_size: int) -> dict[int, dict]:
    """{chunk_id: row} already finished for exactly this checkpoint / norm / eps / chunking."""
    if not chunks_csv.exists():
        return {}
    out = {}
    with chunks_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("checkpoint_path") == str(checkpoint_path) and row.get("attack_norm") == norm
                    and _same(row.get("epsilon_input"), eps_input) and _same(row.get("chunk_size"), chunk_size)):
                out[int(row["chunk_id"])] = row
    return out


def append_chunk_row(chunks_csv: Path, row: dict) -> None:
    new = not chunks_csv.exists()
    with chunks_csv.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CHUNK_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in CHUNK_FIELDS})
        handle.flush()
        os.fsync(handle.fileno())


def attack_counts(model, loader, adversary, device, logger) -> tuple[int, int, int]:
    """(n, clean_correct, robust_correct) over a loader, attacking batch by batch."""
    import torch

    from data_analysis.autoattack_array_eval import run_autoattack_with_fallback

    n = clean = robust = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.no_grad():
            clean += (model(x).argmax(1) == y).sum().item()
        x_adv = run_autoattack_with_fallback(adversary, x, y, logger)
        with torch.no_grad():
            robust += (model(x_adv).argmax(1) == y).sum().item()
        n += y.size(0)
    return n, clean, robust


def make_adversary(model, norm: str, epsilon: float, seed: int, device: str):
    from autoattack import AutoAttack

    from data_analysis.autoattack_array_eval import aa_norm

    return AutoAttack(model, norm=aa_norm(norm), eps=epsilon, seed=seed, version="standard",
                      verbose=False, device=str(device))


def summary_row(chunks: dict[int, dict], *, model_dir: Path, model_name: str, kind: str,
                checkpoint_path: Path, state_key: str, epoch, norm: str, eps_input: float,
                epsilon: float, batch_size: int, chunk_size: int, seed: int) -> dict:
    n = sum(int(r["n"]) for r in chunks.values())
    clean = sum(int(r["clean_correct"]) for r in chunks.values())
    robust = sum(int(r["robust_correct"]) for r in chunks.values())
    return {
        "run_id": RUN_ID,
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "model_name": model_dir.name,
        "checkpoint_kind": kind,
        "checkpoint_path": str(checkpoint_path),
        "state_dict_used": state_key,
        "epoch": epoch,
        "attack_norm": norm,
        "epsilon_input": eps_input,
        "epsilon_eval": epsilon,
        "clean_acc": clean / n * 100.0,
        "robust_acc": robust / n * 100.0,
        "num_images": n,
        "batch_size": batch_size,
        "num_batches": len(chunks),
        "seed": seed,
        "selection_json": FULLVAL_SELECTION,
        "chunk_size": chunk_size,
        "clean_correct": clean,
        "robust_correct": robust,
        "published_name": model_name,
    }


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("autoattack_fullval_eval")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(handler)
    return logger


def run(args: argparse.Namespace, *, load=None, attack=None) -> Optional[dict]:
    """Evaluate one checkpoint. ``load``/``attack`` are injection points for the unit tests."""
    import torch
    from torch.utils.data import DataLoader, Subset

    from data_analysis import autoattack_array_eval as eng

    logger = setup_logger()
    model_dir = Path(args.model_dir)
    checkpoint_path = eng.find_checkpoint_for_kind(model_dir, args.checkpoint_kind)
    if checkpoint_path is None:
        raise SystemExit(f"No '{args.checkpoint_kind}' checkpoint in {model_dir}")
    epsilon = eng.eps_eval(args.norm, args.eps_input)
    model_name = args.model_name or model_dir.name
    logger.info("model=%s dir=%s kind=%s ckpt=%s norm=%s eps_input=%s eps_eval=%s",
                model_name, model_dir, args.checkpoint_kind, checkpoint_path, args.norm, args.eps_input, epsilon)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model, eval_cfg, state_key = (load or eng.load_model)(checkpoint_path, device)
    ds = eng.build_raw_dataset(Path(args.val_dir), eval_cfg)
    stubbed = attack is not None
    attack = attack or attack_counts

    def adversary_for(seed: int):
        return None if stubbed else make_adversary(model, args.norm, epsilon, seed, device)

    def loader_for(indices: list[int]) -> DataLoader:
        return DataLoader(Subset(ds, indices), batch_size=args.batch_size, shuffle=False,
                          num_workers=args.num_workers, pin_memory=True, drop_last=False)

    if args.indices_from_selection:
        sel_path = model_dir / eng.SELECTION_JSON
        indices = [int(i) for i in json.loads(sel_path.read_text())["selected_indices"]]
        logger.info("equivalence check: %d images from %s, bsz=%d", len(indices), sel_path, args.batch_size)
        if args.dry_run:
            return None
        eng.set_seed(args.seed)
        t0 = time.time()
        n, clean, robust = attack(model, loader_for(indices), adversary_for(args.seed), device, logger)
        result = {"n": n, "clean_acc": clean / n * 100.0, "robust_acc": robust / n * 100.0,
                  "seconds": round(time.time() - t0, 1)}
        logger.info("SELCHECK %s", json.dumps(result))
        return result

    n_classes = len(ds.classes)
    if len(ds) != args.expect_images or n_classes != args.expect_classes:
        raise SystemExit(f"{args.val_dir}: {len(ds)} images / {n_classes} classes, expected "
                         f"{args.expect_images} / {args.expect_classes}")

    chunks_csv = model_dir / kind_csv(CHUNKS_CSV, args.checkpoint_kind)
    results_csv = model_dir / kind_csv(RESULTS_CSV, args.checkpoint_kind)
    ranges = chunk_ranges(len(ds), args.chunk_size)
    done = done_chunks(chunks_csv, checkpoint_path, args.norm, args.eps_input, args.chunk_size)
    todo = [k for k in range(len(ranges)) if k not in done]
    logger.info("%d chunks of %d: %d done, %d to run (%s)", len(ranges), args.chunk_size, len(done),
                len(todo), chunks_csv)
    if args.max_chunks is not None:
        todo = todo[: args.max_chunks]
    if args.dry_run:
        logger.info("dry run: would run chunks %s", todo)
        return None

    epoch = eng.extract_epoch_from_checkpoint(checkpoint_path)
    for k in todo:
        start, end = ranges[k]
        eng.set_seed(args.seed + k)
        t0 = time.time()
        n, clean, robust = attack(model, loader_for(list(range(start, end))), adversary_for(args.seed + k),
                                  device, logger)
        row = {
            "run_id": RUN_ID, "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "model_name": model_dir.name, "checkpoint_kind": args.checkpoint_kind,
            "checkpoint_path": str(checkpoint_path), "attack_norm": args.norm,
            "epsilon_input": args.eps_input, "epsilon_eval": epsilon, "chunk_size": args.chunk_size,
            "chunk_id": k, "start": start, "end": end, "n": n, "clean_correct": clean,
            "robust_correct": robust, "batch_size": args.batch_size, "seed": args.seed + k,
            "seconds": round(time.time() - t0, 1), "host": os.uname().nodename,
        }
        append_chunk_row(chunks_csv, row)
        done[k] = row
        logger.info("chunk %d/%d [%d,%d): clean %d/%d robust %d/%d in %.0fs", k + 1, len(ranges), start, end,
                    clean, n, robust, n, row["seconds"])
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(done) < len(ranges):
        logger.info("%d/%d chunks done; no summary yet", len(done), len(ranges))
        return None
    row = summary_row(done, model_dir=model_dir, model_name=model_name, kind=args.checkpoint_kind,
                      checkpoint_path=checkpoint_path, state_key=state_key, epoch=epoch, norm=args.norm,
                      eps_input=args.eps_input, epsilon=epsilon, batch_size=args.batch_size,
                      chunk_size=args.chunk_size, seed=args.seed)
    eng.write_rows(results_csv, [row])
    logger.info("FULLVAL %s %s@%s: clean %.3f robust %.3f on %d images -> %s", model_name, args.norm,
                args.eps_input, row["clean_acc"], row["robust_acc"], row["num_images"], results_csv)
    return row


# --- Botero-side helpers ------------------------------------------------------------------------

def mount_path(cluster_path: str, mount: Path = SLURM_MOUNT) -> Path:
    """A cluster path under /home/ashtomer as seen through the read-only sshfs mount."""
    rel = Path(cluster_path).relative_to(CLUSTER_HOME)
    return mount / rel


def build_manifest(json_path: Path = EXP6_JSON, out: Path = MANIFEST_TSV, mount: Path = SLURM_MOUNT) -> list[dict]:
    """One row per model with a trained norm; side dir when the cluster has no copy of the checkpoint."""
    rows = []
    for m in json.loads(Path(json_path).read_text())["models"]:
        if not m.get("norm"):
            continue
        ckpt = Path(m["checkpoint"])
        # AIRCC-trained models carry their dead AIRCC path in cluster_checkpoint, so also try the
        # cluster's results/models/<run dir>; with neither present, the model is staged in the side dir.
        candidates = [c for c in (m.get("cluster_checkpoint") or "",
                                  f"{CLUSTER_HOME}/projects/ares/results/models/{ckpt.parent.name}/{ckpt.name}")
                      if c.startswith(CLUSTER_HOME + "/")]
        found = next((c for c in candidates if mount_path(c, mount).exists()), None)
        cluster_dir = str(Path(found).parent) if found else f"{CLUSTER_SIDE_DIR}/{ckpt.parent.name}"
        rows.append({
            "model_name": m["model_name"], "cluster_model_dir": cluster_dir,
            "botero_model_dir": str(ckpt.parent), "kind": m["checkpoint_kind"],
            "checkpoint_file": ckpt.name, "norm": m["norm"], "eps": float(m["eps"]),
        })
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def read_manifest(path: Path = MANIFEST_TSV) -> list[dict]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _sweep_cell(model_dir: Path, kind: str, norm: str, eps: float) -> Optional[dict]:
    path = model_dir / kind_csv("autoattack_sweep_results.csv", kind)
    if not path.exists():
        return None
    for row in csv.DictReader(path.open(newline="")):
        if row.get("attack_norm") == norm and _same(row.get("epsilon_input"), eps):
            return row
    return None


def collect(manifest: Path = MANIFEST_TSV, out: Path = COLLECT_CSV, mount: Path = SLURM_MOUNT) -> list[dict]:
    rows = []
    for m in read_manifest(manifest):
        kind, norm, eps = m["kind"], m["norm"], float(m["eps"])
        cdir = mount_path(m["cluster_model_dir"], mount)
        ref = _sweep_cell(cdir, kind, norm, eps) or _sweep_cell(Path(m["botero_model_dir"]), kind, norm, eps)
        chunks_csv = cdir / kind_csv(CHUNKS_CSV, kind)
        n_chunks = 0
        if chunks_csv.exists():
            n_chunks = len({r["chunk_id"] for r in csv.DictReader(chunks_csv.open(newline=""))
                            if r.get("attack_norm") == norm and _same(r.get("epsilon_input"), eps)})
        full = _fullval_cell(cdir, kind, norm, eps)
        row = {"model_name": m["model_name"], "kind": kind, "norm": norm, "eps": eps,
               "chunks_done": n_chunks,
               "aa_1024": float(ref["robust_acc"]) if ref else None,
               "clean_1024": float(ref["clean_acc"]) if ref else None,
               "aa_50k": float(full["robust_acc"]) if full else None,
               "clean_50k": float(full["clean_acc"]) if full else None}
        if row["aa_1024"] is not None and row["aa_50k"] is not None:
            p = row["aa_50k"] / 100.0
            se = math.sqrt(max(p * (1 - p), 1e-12) / 1024) * 100.0
            row["delta"] = round(row["aa_50k"] - row["aa_1024"], 3)
            row["se_1024"] = round(se, 3)
            row["outlier_3se"] = abs(row["delta"]) > 3 * se
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model_name", "kind", "norm", "eps", "chunks_done", "aa_1024", "clean_1024", "aa_50k",
              "clean_50k", "delta", "se_1024", "outlier_3se"]
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _fullval_cell(model_dir: Path, kind: str, norm: str, eps: float) -> Optional[dict]:
    path = model_dir / kind_csv(RESULTS_CSV, kind)
    if not path.exists():
        return None
    for row in csv.DictReader(path.open(newline="")):
        if row.get("attack_norm") == norm and _same(row.get("epsilon_input"), eps):
            return row
    return None


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--checkpoint-kind", choices=("best", "last", "advbest"))
    p.add_argument("--norm", choices=("linf", "l2", "l1"))
    p.add_argument("--eps-input", type=float)
    p.add_argument("--model-name", default=None, help="Published name, recorded in the summary row.")
    p.add_argument("--val-dir", type=Path, default=Path("/groups/golan_neurogroup/bml_group/datasets/imagenet/val"))
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--expect-images", type=int, default=DEFAULT_EXPECT_IMAGES)
    p.add_argument("--expect-classes", type=int, default=DEFAULT_EXPECT_CLASSES)
    p.add_argument("--max-chunks", type=int, default=None, help="Run at most N missing chunks (smoke test).")
    p.add_argument("--indices-from-selection", action="store_true",
                   help="Equivalence check on the model's 1024-image sweep selection; writes nothing.")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--build-manifest", action="store_true", help="Botero: write the Exp 6 manifest TSV.")
    p.add_argument("--collect", action="store_true", help="Botero: tabulate 50k vs 1024 via ~/slurm_mount.")
    args = p.parse_args(argv)
    if not (args.build_manifest or args.collect):
        missing = [f for f in ("model_dir", "checkpoint_kind", "norm", "eps_input") if getattr(args, f) is None]
        if missing:
            p.error("missing " + ", ".join("--" + f.replace("_", "-") for f in missing))
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.build_manifest:
        for r in build_manifest():
            print("\t".join(str(r[f]) for f in MANIFEST_FIELDS))
        print(f"-> {MANIFEST_TSV}")
        return
    if args.collect:
        for r in collect():
            print(r)
        print(f"-> {COLLECT_CSV}")
        return
    run(args)


if __name__ == "__main__":
    main()
