#!/usr/bin/env python3
"""One-off space cleanup of the Slurm group filesystem (tomerash/), checkpoints only.

Plan of record: ~/.claude/plans/quizzical-dancing-pudding.md (2026-12-22). Rules:

* Only files on the CLUSTER are removed. Botero (/mnt/data4t/models, /mnt/data/models) and the
  QNAP (/mnt/botero/slurm_archive) are only ever read, to prove a copy exists.
* Only checkpoint files are removed (``*.pth.tar`` / ``*.ckpt``). Logs, CSVs (AA results),
  hydra configs, images and directories always stay. No ``rm -r`` anywhere.
* Tiers:
    1  checkpoint-N.pth.tar (intermediate, never backed up by design) in results/models,
       results/models/for deletion, results/models_failed. Skips live dirs of a running/eval
       model, and dirs without last.pth.tar or whose newest checkpoint-N is newer than last.
    2  every .pth.tar of a "retired" model dir (not an sjm DB row, not any CSV row's
       dependency) whose copy exists on BOTH the QNAP and Botero with the same sha256.
    3  .pth.tar in results/models_failed whose QNAP copy has the same sha256.
    4  madry_orig_robustmodels/*.ckpt whose Botero /mnt/data/models copy has the same sha256.
* Why deletion cannot propagate: backup_slurm_models.sh (route 1) has no --delete and excludes
  checkpoint-N; route 2 reads only the QNAP plus the sjm DB, which this never touches.

Flow (Botero side unless marked):

    python scripts/cluster_cleanup.py scan                 # ssh scan -> manifests + summary
    python scripts/cluster_cleanup.py apply --tier 1       # dry run; add --yes to delete
    python scripts/cluster_cleanup.py push                 # copy manifests to the cluster
    sbatch scripts/cluster_cleanup_hash.sbatch <workdir>   # [cluster] sha256 of tiers 2-4
    python scripts/cluster_cleanup.py hash-local           # sha256 of the QNAP/Botero copies
    python scripts/cluster_cleanup.py apply --tier 2 --yes # only rows whose hashes all agree

The ``remote-*`` subcommands run on the cluster (stdlib only, Python 3.9).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as _dt
import glob
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SLURM_HOST = os.environ.get("SLURM_SSH_HOST", "slurm")
CL_ROOT = "/groups/golan_neurogroup/bml_group/tomerash"
CL_REPO = "/home/ashtomer/projects/ares"
CL_DB = f"{CL_REPO}/slurm_job_manager/jobs.sqlite"
MODELS = "advmodels/results/models/"
FAILED = "advmodels/results/models_failed/"
FORDEL = MODELS + "for deletion/"
MADRY = "madry_orig_robustmodels/"
QNAP = Path("/mnt/botero/slurm_archive")
BOTERO_MODELS = Path("/mnt/data4t/models")
BOTERO_MADRY = Path("/mnt/data/models")
CKPT_N = re.compile(r"^checkpoint-\d+\.pth\.tar$")
DELETABLE = re.compile(r"\.(pth\.tar|ckpt)$")
# DB statuses whose live model dir may be written right now.
ACTIVE = {"running", "eval", "claimed"}
TAG = os.environ.get("CLEANUP_TAG", "2026-12-22")
WORK = REPO / "slurm_job_manager" / "logs" / f"cluster_cleanup_{TAG}"
CL_WORK = f"{CL_REPO}/slurm_job_manager/logs/cluster_cleanup_{TAG}"
FIELDS = ["tier", "path", "size", "mtime_ns", "ino", "nlink", "model", "copy_qnap", "copy_botero"]


def log(msg: str) -> None:
    print(f"[cleanup] {_dt.datetime.now().isoformat(timespec='seconds')} {msg}", flush=True)


def mtime_ns_from_find(s: str) -> int:
    """find's %T@ ('1734567890.1234567890') -> exact integer ns, no float rounding."""
    sec, _, frac = s.partition(".")
    return int(sec) * 1_000_000_000 + int((frac + "000000000")[:9])


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_dir(rel: str, root: str) -> str:
    """'advmodels/results/models/swin_b/l1_1_init1/periodic/epoch_0010.pth.tar' -> 'swin_b/l1_1_init1'."""
    parts = rel[len(root):].split("/")[:-1]
    if "periodic" in parts:
        parts = parts[: parts.index("periodic")]
    return "/".join(parts)


def read_tsv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def db_status(db: str) -> dict[str, str]:
    con = sqlite3.connect(f"file:{db}?immutable=1", uri=True)
    return {n: s for n, s in con.execute("SELECT model_name, status FROM jobs")}


# --- cluster-side subcommands -----------------------------------------------------------------

def remote_scan(_args) -> None:
    """Print every checkpoint-like or >1MiB file under CL_ROOT, then the DB rows."""
    os.chdir(CL_ROOT)
    out = subprocess.run(
        ["find", ".", "-xdev", "-type", "f", "(", "-size", "+1M", "-o", "-name", "*.pth.tar",
         "-o", "-name", "*.ckpt", ")", "-printf", "F\t%s\t%i\t%n\t%T@\t%P\n"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=False).stdout
    sys.stdout.write(out)
    for name, status in db_status(CL_DB).items():
        sys.stdout.write(f"D\t{name}\t{status}\n")


def remote_hash(args) -> None:
    """[sbatch] sha256 of every tier-2/3/4 cluster file -> hashes_cluster.tsv in the workdir."""
    work = Path(args.workdir)
    rows = []
    for t in (2, 3, 4):
        p = work / f"tier{t}.tsv"
        if p.exists():
            rows += read_tsv(p)
    out = work / "hashes_cluster.tsv"
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            k, _, v = line.partition("\t")
            done[k] = v
    todo = sorted({r["path"] for r in rows} - set(done))
    log(f"{len(rows)} rows, {len(done)} already hashed, {len(todo)} to go")

    def one(rel):
        try:
            return rel, sha256_file(f"{CL_ROOT}/{rel}")
        except OSError as exc:
            return rel, f"ERROR:{exc}"

    with open(out, "a") as fh, cf.ThreadPoolExecutor(args.threads) as ex:
        for i, (rel, digest) in enumerate(ex.map(one, todo), 1):
            fh.write(f"{rel}\t{digest}\n")
            fh.flush()
            if i % 50 == 0:
                log(f"{i}/{len(todo)}")
    log("done")


def remote_apply(args) -> None:
    """Delete exactly the rows of a delete list, after re-checking every guard."""
    rows = read_tsv(Path(args.list))
    status = db_status(CL_DB)
    active = {n for n, s in status.items() if s in ACTIVE}
    deleted = skipped = 0
    freed_apparent = 0
    logf = open(args.list + (".applied.log" if args.yes else ".dryrun.log"), "a")
    for r in rows:
        rel = r["path"]
        full = os.path.join(CL_ROOT, rel)
        why = None
        if not DELETABLE.search(rel) or ".." in rel.split("/"):
            why = "not a checkpoint name"
        elif rel.startswith(MODELS) and not rel.startswith(FORDEL) and model_dir(rel, MODELS) in active:
            why = f"model is {status[model_dir(rel, MODELS)]}"
        elif r.get("tier") == "2" and model_dir(rel, MODELS) in status:
            why = "retired dir is now an sjm DB row"
        else:
            try:
                st = os.lstat(full)
            except FileNotFoundError:
                why = "gone"
                st = None
            if st is not None:
                if not os.path.isfile(full) or os.path.islink(full):
                    why = "not a regular file"
                elif st.st_size != int(r["size"]) or st.st_mtime_ns != int(r["mtime_ns"]):
                    why = "changed since scan"
        if why:
            skipped += 1
            logf.write(f"SKIP\t{why}\t{rel}\n")
            continue
        if args.yes:
            os.remove(full)
        deleted += 1
        freed_apparent += int(r["size"])
        logf.write(f"{'DELETED' if args.yes else 'WOULD-DELETE'}\t{rel}\n")
    logf.close()
    print(json.dumps({"deleted" if args.yes else "would_delete": deleted, "skipped": skipped,
                      "apparent_gb": round(freed_apparent / 1e9, 1)}))


# --- Botero-side subcommands ------------------------------------------------------------------

def ssh(cmd: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=30", SLURM_HOST, cmd],
                          text=True, **kw)


def botero_model_index() -> dict[str, Path]:
    """Botero dir name -> path, e.g. 'swin_b_l1_1_init1' -> /mnt/data4t/models/swin_b/swin_b_l1_1_init1."""
    idx = {}
    for arch in BOTERO_MODELS.iterdir():
        if arch.name.startswith("_") or not arch.is_dir():
            continue
        for d in arch.iterdir():
            idx.setdefault(d.name, d)
    return idx


def size_of(p: Path) -> int | None:
    try:
        return p.stat().st_size
    except OSError:
        return None


def scan(_args) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    log(f"scanning {SLURM_HOST}:{CL_ROOT} (read-only)")
    res = ssh(f"cd {CL_REPO} && python3 scripts/cluster_cleanup.py remote-scan",
              stdout=subprocess.PIPE, check=True)
    files, status = [], {}
    for line in res.stdout.splitlines():
        f = line.split("\t")
        if f[0] == "F":
            files.append({"size": int(f[1]), "ino": f[2], "nlink": int(f[3]),
                          "mtime_ns": mtime_ns_from_find(f[4]), "path": f[5]})
        elif f[0] == "D":
            status[f[1]] = f[2]
    (WORK / "scan_files.tsv").write_text(
        "".join(f"{x['size']}\t{x['ino']}\t{x['nlink']}\t{x['mtime_ns']}\t{x['path']}\n" for x in files))
    log(f"{len(files)} files, {len(status)} DB rows")
    active = {n for n, s in status.items() if s in ACTIVE}

    deps = set()
    for f in glob.glob(str(REPO / "slurm_job_manager" / "csv" / "*.csv")):
        for r in csv.DictReader(open(f)):
            d = (r.get("dependency_model_name") or "").strip()
            if d:
                deps.add(d)

    # last.pth.tar mtime per live/failed model dir, newest checkpoint-N per dir
    last_mt, newest_n = {}, defaultdict(int)
    for x in files:
        p = x["path"]
        for root in (MODELS, FAILED):
            if p.startswith(root) and not p.startswith(FORDEL):
                key = root + model_dir(p, root)
                name = p.rsplit("/", 1)[-1]
                if name == "last.pth.tar" and "/periodic/" not in p:
                    last_mt[key] = x["mtime_ns"]
                elif CKPT_N.match(name):
                    newest_n[key] = max(newest_n[key], x["mtime_ns"])

    tiers = defaultdict(list)
    held = []
    retired_files = defaultdict(list)
    bidx = botero_model_index()
    for x in files:
        p = x["path"]
        name = p.rsplit("/", 1)[-1]
        row = dict(x)
        if CKPT_N.match(name) and (p.startswith(MODELS) or p.startswith(FAILED)):
            if p.startswith(FORDEL):
                row.update(tier=1, model="for deletion/" + p[len(FORDEL):].split("/")[0])
                tiers[1].append(row)
                continue
            root = MODELS if p.startswith(MODELS) else FAILED
            m = model_dir(p, root)
            key = root + m
            row.update(tier=1, model=m)
            if root == MODELS and m in active:
                held.append((1, m, f"DB status {status[m]}"))
            elif key not in last_mt:
                held.append((1, m, "no last.pth.tar: checkpoint-N may be the only copy"))
            elif newest_n[key] > last_mt[key] + 3600 * 10**9:
                held.append((1, m, "checkpoint-N newer than last.pth.tar"))
            else:
                tiers[1].append(row)
        elif p.startswith(MODELS) and not p.startswith(FORDEL) and p.endswith(".pth.tar") \
                and name != "tmp.pth.tar":
            m = model_dir(p, MODELS)
            if m and m not in status and m not in deps:
                retired_files[m].append(row)
        elif p.startswith(FAILED) and p.endswith(".pth.tar") and name != "tmp.pth.tar":
            q = QNAP / p[len("advmodels/results/"):]
            row.update(tier=3, model=model_dir(p, FAILED), copy_qnap=str(q))
            if size_of(q) == x["size"]:
                tiers[3].append(row)
            else:
                held.append((3, row["model"], f"no same-size QNAP copy: {name}"))
        elif p.startswith(MADRY) and p.endswith(".ckpt"):
            b = BOTERO_MADRY / name
            row.update(tier=4, model=name, copy_botero=str(b))
            if size_of(b) == x["size"]:
                tiers[4].append(row)
            else:
                held.append((4, name, "no same-size Botero copy"))

    for m, rows in sorted(retired_files.items()):
        bdir = bidx.get(m.replace("/", "_"))
        ok = []
        for row in rows:
            rel_in_model = row["path"][len(MODELS) + len(m) + 1:]
            q = QNAP / row["path"][len("advmodels/results/"):]
            b = (bdir / rel_in_model) if bdir else None
            if size_of(q) == row["size"] and b is not None and size_of(b) == row["size"]:
                row.update(tier=2, model=m, copy_qnap=str(q), copy_botero=str(b))
                ok.append(row)
            else:
                held.append((2, m, f"missing copy ({'no Botero dir' if bdir is None else 'size'}): "
                                   f"{rel_in_model}"))
        tiers[2] += ok

    for t in (1, 2, 3, 4):
        write_tsv(WORK / f"tier{t}.tsv", tiers[t], FIELDS)
    with open(WORK / "held.tsv", "w") as fh:
        for t, m, why in sorted(set(held)):
            fh.write(f"{t}\t{m}\t{why}\n")
    held_dirs = defaultdict(set)
    for t, m, _ in held:
        held_dirs[t].add(m)

    # Hardlink-aware: an inode frees space only once every one of its links is deleted, so the
    # estimate is cumulative over tiers 1..t (model_best/last often share an inode with a
    # checkpoint-N).
    summary, picked, sizes = {}, defaultdict(int), {}
    for t in (1, 2, 3, 4):
        for r in tiers[t]:
            picked[r["ino"]] += 1
            sizes[r["ino"]] = (r["size"], r["nlink"])
        summary[t] = {"files": len(tiers[t]), "dirs": len({r["model"] for r in tiers[t]}),
                      "apparent_gb": round(sum(r["size"] for r in tiers[t]) / 1e9, 1),
                      "freed_through_this_tier_gb": round(
                          sum(sz for ino, (sz, nl) in sizes.items() if picked[ino] >= nl) / 1e9, 1),
                      "held_dirs": len(held_dirs[t])}
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    log(f"manifests in {WORK}")


def push(_args) -> None:
    ssh(f"mkdir -p {CL_WORK}", check=True)
    names = [f"tier{t}.tsv" for t in (1, 2, 3, 4)]
    subprocess.run(["scp", "-q", *[str(WORK / n) for n in names], f"{SLURM_HOST}:{CL_WORK}/"], check=True)
    log(f"pushed {names} -> {SLURM_HOST}:{CL_WORK}")


def hash_local(args) -> None:
    """sha256 of the QNAP / Botero copies named in tiers 2-4 (read-only), resumable."""
    out = WORK / "hashes_local.tsv"
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            k, _, v = line.partition("\t")
            done[k] = v
    paths = set()
    for t in args.tiers:
        for r in read_tsv(WORK / f"tier{t}.tsv"):
            for c in ("copy_qnap", "copy_botero"):
                if r.get(c):
                    paths.add(r[c])
    todo = sorted(paths - set(done))
    log(f"{len(paths)} copies, {len(todo)} to hash")

    def one(p):
        try:
            return p, sha256_file(p)
        except OSError as exc:
            return p, f"ERROR:{exc}"

    with open(out, "a") as fh, cf.ThreadPoolExecutor(args.threads) as ex:
        for i, (p, d) in enumerate(ex.map(one, todo), 1):
            fh.write(f"{p}\t{d}\n")
            fh.flush()
            if i % 50 == 0:
                log(f"{i}/{len(todo)}")
    log("done")


def apply(args) -> None:
    t = args.tier
    rows = read_tsv(WORK / f"tier{t}.tsv")
    if t > 1:
        subprocess.run(["scp", "-q", f"{SLURM_HOST}:{CL_WORK}/hashes_cluster.tsv",
                        str(WORK / "hashes_cluster.tsv")], check=True)
        ch = dict(l.split("\t", 1) for l in (WORK / "hashes_cluster.tsv").read_text().splitlines())
        lh = dict(l.split("\t", 1) for l in (WORK / "hashes_local.tsv").read_text().splitlines())
        keep, bad = [], []
        for r in rows:
            c = ch.get(r["path"])
            need = [r[k] for k in ("copy_qnap", "copy_botero") if r.get(k)]
            if c and not c.startswith("ERROR") and need and all(lh.get(p) == c for p in need):
                keep.append(r)
            else:
                bad.append(r)
        with open(WORK / f"tier{t}.hash_mismatch.tsv", "w") as fh:
            for r in bad:
                fh.write(f"{r['path']}\tcluster={ch.get(r['path'])}\t" +
                         "\t".join(f"{p}={lh.get(p)}" for p in
                                   (r.get('copy_qnap'), r.get('copy_botero')) if p) + "\n")
        log(f"tier {t}: {len(keep)} verified, {len(bad)} NOT verified (kept on the cluster)")
        rows = keep
    lst = WORK / f"delete_tier{t}.tsv"
    write_tsv(lst, rows, FIELDS)
    ssh(f"mkdir -p {CL_WORK}", check=True)
    subprocess.run(["scp", "-q", str(lst), f"{SLURM_HOST}:{CL_WORK}/"], check=True)
    df = "df -B1 --output=used,avail /groups/golan_neurogroup | tail -1"
    before = ssh(df, stdout=subprocess.PIPE, check=True).stdout.split()
    res = ssh(f"cd {CL_REPO} && python3 scripts/cluster_cleanup.py remote-apply "
              f"--list {CL_WORK}/{lst.name}" + (" --yes" if args.yes else ""),
              stdout=subprocess.PIPE, check=True)
    after = ssh(df, stdout=subprocess.PIPE, check=True).stdout.split()
    print(res.stdout.strip())
    log(f"tier {t} {'APPLIED' if args.yes else 'dry run'}: df used {int(before[0]) / 1e12:.3f} -> "
        f"{int(after[0]) / 1e12:.3f} TB, avail {int(before[1]) / 1e12:.3f} -> {int(after[1]) / 1e12:.3f} TB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("remote-scan").set_defaults(fn=remote_scan)
    p = sub.add_parser("remote-hash")
    p.add_argument("--workdir", default=CL_WORK)
    p.add_argument("--threads", type=int, default=8)
    p.set_defaults(fn=remote_hash)
    p = sub.add_parser("remote-apply")
    p.add_argument("--list", required=True)
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=remote_apply)
    sub.add_parser("scan").set_defaults(fn=scan)
    sub.add_parser("push").set_defaults(fn=push)
    p = sub.add_parser("hash-local")
    p.add_argument("--tiers", type=int, nargs="+", default=[2, 3, 4])
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(fn=hash_local)
    p = sub.add_parser("apply")
    p.add_argument("--tier", type=int, choices=[1, 2, 3, 4], required=True)
    p.add_argument("--yes", action="store_true", help="actually delete (default: dry run)")
    p.set_defaults(fn=apply)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
