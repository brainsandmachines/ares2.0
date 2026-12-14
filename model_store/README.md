# `model_store` — the curated model tree

Three trees, one purpose: give every trained checkpoint exactly one canonical home,
and one obvious answer to *"where is the best checkpoint for model X?"*.

| tree | what it is | written by |
|---|---|---|
| `/mnt/botero/{aircc,slurm}_archive` | the QNAP master archive. **Read-only from here.** | `slurm_job_manager/scripts/backup_slurm_models.sh` — append-only |
| `/mnt/data4t/models` | the curated working copy: every model, every keeper checkpoint, **no** `checkpoint-N` | `model_store.backfill` (QNAP copies) + `model_store.build_models` (hardlinks, local archives only) |
| `/mnt/data4t/models_for_experiments` | `<arch>/<protocol>/<norm>/<name>.pth.tar` symlinks to the blessed checkpoint | `model_store.build_experiments` |

`models_for_experiments` is the root `epsilon_bounded_contstim` reads
(`conf/machine/botero.yaml: models_zoo_path`).

## The two weekly routes

```
slurm results/models
    |  route 1  Sun 09:00  slurm_job_manager/scripts/backup_slurm_models.sh
    |           rsync over ssh, append-only, no checkpoint-N, skips running models
    v
/mnt/botero/slurm_archive          <- the master. Nothing local is authoritative.
    |  route 2  Mon 09:00  model_store/scripts/ms_weekly_sync.sh
    |           backfill --roots qnap-slurm: update-only, no checkpoint-N
    v
/mnt/data4t/models
    |           same script: build_experiments, relative symlinks
    v
/mnt/data4t/models_for_experiments  <- what experiments on Botero load
```

They are **independent on purpose**. Route 1 pulls ~0.9 TB over ssh and must not be
reported as failed because an index rebuild afterwards failed — that is exactly what
used to happen, and its zoo→QNAP leg could never succeed anyway (`/mnt/botero` is CIFS
with `nounix`, so creating a symlink there returns EIO). Route 2 must be re-runnable on
its own without re-pulling any of those bytes. They share only the archive, plus one
`flock` on route 1's lock so route 2 never indexes a half-finished pull.

**Experiments always read local copies.** Every link in `models_for_experiments` is
*relative* into `../models/` on `/mnt/data4t`; none points at the QNAP, and
`ms_weekly_sync.sh` fails if one ever does.

**A finished Slurm rerun replaces Botero's copy even at the same epoch.** Backfill
normally replaces a local checkpoint only when the QNAP copy is at a *higher* epoch
(mtime lies here — see below). But a run reset and retrained on Slurm ends at the
same final epoch as the run it replaces, and its peak can land earlier, so its
`last` (and sometimes `best`/`advbest`) would never arrive while its AA results
would — leaving a dir whose scores describe checkpoints it no longer holds. For the
`qnap-slurm` root only, an equal-or-lower-epoch checkpoint is pulled (reason
`qnap-slurm-rerun`) when the sjm DB row is `finished`, the QNAP `last.pth.tar` is at
least as far along as Botero's (so a part-way snapshot never replaces a complete
run), and sha256 says the bytes differ. The AIRCC root keeps the strict rule.

**AA results travel only with their checkpoint.** Backfill decides each file on its
own: checkpoints on epoch, metadata on mtime. Without a guard, a source dir's newer
sweep CSVs could land beside a *different* checkpoint of the same kind. That is how a
failed first attempt's 0.0-robust grids ended up next to the AIRCC rerun's checkpoints
in five store dirs (`aircc_copy_audit.md`, 2026-10-07), and how they came back every
Monday. So the three `autoattack_sweep_results*.csv`, `autoattack_eps_norm_scores.json`
and the comparison `.png` are pulled only when the source dir's checkpoint(s) match
what the destination will hold after the pass. "Match" means same size and mtime, else
the same sha256. A source that lacks the checkpoint cannot vouch for the
destination's. Held-back files appear in `04_backfill_plan.csv` as
`skip-result-other-checkpoint`, with the reason in `detail`, and are never pulled.

Two guards on route 2 worth knowing about, both about `--delete` in
`build_experiments.sync_into_place`:

- the zoo publishes only models with a DB-recorded `best_checkpoint`, and
  `census._read_db` returns `[]` for a DB path that does not exist — which is how
  `~/slurm_mount` looks when the sshfs has dropped. Route 2 therefore checks the sjm DB
  is readable and non-empty *before* rebuilding, and refuses otherwise.
- `--min-entries N` refuses a plan smaller than N. Route 2 passes 80% of the live entry
  count. A hand-run `ms_run.sh zoo-apply` passes none, so a deliberate large prune still
  works.

## Layout

```
/mnt/data4t/models/
├── convnext_base/convnext_base_l2_4_init1/{last,model_best,model_best_adv}.pth.tar
│                                          periodic/epoch_0090.pth.tar
│                                          log.txt summary.csv hydra_config.yaml
│                                          autoattack_sweep_results*.csv
│                                          _alt/data4t-aircc/log.txt   <- superseded metadata
├── convnext_small/convnext_small_l2trades_2_init1/...
├── swin_b/swin_b_l2_4_init1/...                    (was swin_b/l2_4_init1)
├── vit_b_cvst/vit_b_cvst_linf_cont4to8_init1/...
├── vit_m_cvst/...
├── _legacy/
│   ├── old_models/...            42 dirs
│   ├── vit_b_cvst_broken/...     14 dirs
│   └── unparsed/...              config and folder name disagree
└── _meta/                        archive-level provenance no model dir owns
    ├── aircc_archive/aircc_jobs_final_latest.sqlite   <- blesses 123 zoo entries
    ├── aircc_archive/pruned_20260827.manifest.jsonl
    └── {aircc,slurm}_archive/... runtime-comparison runs, old helper scripts

/mnt/data4t/models_for_experiments/
├── convnext_base/madry/l2/convnext_base_l2_4_init1.pth.tar    -> ../../../../models/...
├── convnext_base/baseline/convnext_base_baseline_init0.pth.tar
├── swin_b/madry/l1/swin_b_l1_2_init1.pth.tar
└── manifest.csv          model, kind, which rule chose it, target sha256
```

**The arch is always in the name.** The Slurm ViT/Swin dirs are named
`swin_b/l2_4_init1` with the arch only in the parent, and all 31 `swin_b` leaf
names are also `vit_b_cvst` leaf names — so anything keyed on the leaf silently
merges the two lanes. `naming.canonical_name` normalises that away.

## Running a pass

Every pass is dry-run by default, idempotent, resumable, and gets its own tmux
session. Logs and lock/stamp files go to `slurm_job_manager/logs/reorg/`
(local disk, gitignored — never the CIFS share, where `flock` is not dependable).

```bash
tmux new -s ms_conflicts 'model_store/scripts/ms_run.sh conflicts; read'
model_store/scripts/ms_run.sh            # lists every pass
```

| pass | step | effect |
|---|---|---|
| `dupes` | 1 | QNAP duplicate report → `01_qnap_duplicates.{md,csv}` |
| `conflicts` | 2 | merge-decision list → `02_merge_decisions.{md,csv}` — **the gate** |
| `build` / `build-apply` | 3 | hardlink `models/` (0 bytes) |
| `backfill` / `backfill-apply` | 4 | pull what the QNAP has and data4t lacks (**real copies**); `-- --roots qnap-slurm` to limit the source |
| `promotions` | 5 | recover the `/mnt/data` promotion decisions → `05_promotions.{md,csv}` |
| `zoo` / `zoo-apply` | 6 | build the symlink tree |
| `stage-data4t[-apply]` | 7 | `mv` archive leftovers → `pending_deletion/<date>/` |
| `stage-data[-apply]` | 8 | `mv` verified `/mnt/data` duplicates → `pending_deletion/<date>/` |
| `census` / `legacy` | — | inventory and the `_legacy/` listing |

Steps 4 and 6 also run every Monday from `model_store/scripts/ms_weekly_sync.sh`
(route 2 above), so models that finish during the week appear in both trees without
anyone doing anything. That script takes `--dry-run`.

**Step 3 is not in the weekly chain.** It hardlinks from `/mnt/data4t/{slurm,aircc}_archive`,
and those trees are frozen — route 1 writes straight to the QNAP now, so nothing refreshes
them. It stays a manual pass. The consequence is that models arriving after the cutover land
in `models/` as real copies (`nlink == 1`) rather than hardlinks: unavoidable, since there is
no local archive left to link against, and still exactly one copy on `/dev/sda1`. Note this
weakens rule 3 below for those models — `nlink == 1` no longer *only* means "discard".

## Three things worth knowing before changing any of this

**1. mtime lies; content decides.** 70 AIRCC `model_best.pth.tar` files carry the
mtime `2026-08-10 11:12:0x` — written within seconds of each other by a bulk
rewrite, not by training. Sampled pairs that a newest-wins rule would have
resolved in AIRCC's favour turned out byte-identical to the Slurm copy. So size +
mtime is only a pre-filter (`hashes.same_content`) and sha256 is the arbiter. The
Step 1 report bears this out: of 99 models present in both QNAP archives, 91 are
pure mirrors and only 8 diverge at all.

**2. Never write *through* a hardlink.** After Step 3 every file in `models/` is
the same inode as the archive copy. `rsync` writes a temp file and renames, which
breaks the link and leaves the archive intact — but `--inplace` / `--append` would
modify the archive's bytes, corrupting the master. Verified both ways; see the
comment on `backfill.RSYNC_BASE`. Do not add those flags.

**3. `nlink == 1` is the discard test.** Because Step 3 hardlinks every keeper,
`find <archive> -type f -links 1` afterwards *is* the set of files nothing in
`models/` references. Step 7 stages exactly that set, so the filesystem decides
what is safe to remove rather than a list this package has to be trusted to
compute. Step 7 additionally refuses if it finds an unlinked keeper the approved
decisions do not explain, because that means Step 3 skipped a model.

## Nothing here deletes

Removals are a same-filesystem `mv` into `pending_deletion/<date>/`, with a
`MANIFEST.csv` and a `README.md`; the user erases that directory by hand. So
staging frees **zero** bytes on its own, by design — `rsync --delete` would be an
irreversible erase. `model_store.stage --unstage <root>` puts it all back.

The one `--delete` in the package prunes stale *symlinks* from
`models_for_experiments` (`build_experiments.sync_into_place`). It cannot touch a
checkpoint.

## Decomposition precedence

`census._decompose`, most authoritative first:

1. **the job-manager CSVs** — `arch, protocol, threat_norm, threat_eps, init` as
   explicit columns, joined on `model_name`. Authoritative only when a DB row
   proves that CSV launched the run: `aircc/.../csv/convnext_small.csv` is a plan
   that was never run there, yet 40 of its 312 rows name-collide with real Slurm
   convnext_small dirs.
2. **the model's own config** — `config_reader`, two generations: flat `args.yaml`
   (older, `experiment_name` is null so the name comes from `output_dir`) and
   nested `hydra_config.yaml`. All 174 convnext_small dirs have one; none is
   missing.
3. **the folder name** — cross-check only. Where it disagrees with the config the
   model goes to `_legacy/unparsed/` and is reported, never guessed.

## Which checkpoint gets blessed

`build_experiments._resolve_kind`, and every entry records which rule fired:

0. `model_store/blessing_overrides.csv` — a hand correction for a model whose DB
   record is wrong. Because the Monday rebuild regenerates every link from the DBs, a
   link fixed by hand would be reverted; an override row is checked in and re-applied
   each run. A row sets either or both of:
   - `checkpoint` (rule `override`) — link this keeper instead of the DB's choice. It
     also publishes a model the pass would otherwise skip: one the DB never blessed,
     or a run that finished but whose row ended `failed` (e.g. on a DB-write crash) —
     `is_trained` sees only the frozen archive trees and `status == 'finished'`, and
     such a run reached `models/` by backfill;
   - `publish_as` — publish the model under another name. The checkpoint still comes
     from the source model's own dir, and the model that already carried that name
     is dropped (a `superseded` gap) — but only once the rename itself resolved.
     Used for the AIRCC `cont*_init0` rows whose DB entry points at a `pgd5` rerun.

   Every row needs a `reason` (written to the manifest's `note`); a malformed row
   aborts the run, and an override matching no published model shows up as an
   `override-unused` gap.

   `model_store/zoo_excludes.csv` is the other half: `fnmatch` globs over the relpath
   (`*` crosses `/`) that are never published, each with a reason — e.g.
   `*_resetepoch.pth.tar`, since experiments use the DVD `contepoch` variants. Excluded
   models are `excluded` gaps; a glob matching nothing is an `exclude-unused` gap.
1. `jobs.best_checkpoint` — **basename only**. When a name has a row in both DBs
   (AIRCC froze some runs as `running` that Slurm later finished), a blessed row beats
   an unblessed one, and between two alike the live sjm DB beats the frozen AIRCC
   snapshot (`census._row_beats`). The column holds three different
   cluster roots (`/home/ashtomer/projects/ares/results`,
   `/groups/golan_neurogroup/.../advmodels/results`,
   `/shared/cycle2_bgu_golan_prj/.../ares/results`), two of which no longer exist.
2. the kind recovered from `/mnt/data/robustness_models` by sha256
   (`promotions`) — this is how convnext_small gets a decision at all, since
   neither DB has a row for it and none of its dirs has an
   `autoattack_eps_norm_scores.json`.
3. `best_checkpoint_for_threat()` over the AutoAttack sweep CSVs
   (`aircc/aircc_job_manager/best_checkpoint.py`) — needs pandas, which is why
   `ms_run.sh` uses the `ares` conda env rather than base python.
4. `model_best.pth.tar`, labelled `fallback` so it is never mistaken for a score.

## Publishing to Hugging Face

`model_store.hf_export` publishes the zoo's **EMA weights** to the private repo
`BrainsAndMachinesLab/robustness_models`. Uploading is always a manual, approved step. The
Monday sync only *proposes* (see "Weekly upload proposals" below):

```bash
tmux new -s ms_hf 'model_store/scripts/ms_run.sh hf; read'        # plan: new / changed / unchanged / orphans
tmux new -s ms_hf 'model_store/scripts/ms_run.sh hf-apply; read'  # export into the mirror, then upload
```

It works on a local mirror of the repo, `/mnt/data4t/hf_robustness_models` (not under
`models/`), which is exactly what the Hub holds:

```
README.md, manifest.csv                                   regenerated on every apply
<arch>/<protocol>/[<norm>/]<name>/model.safetensors       state_dict_ema only (~350 MB)
<arch>/<protocol>/[<norm>/]<name>/metadata.json           builder arch, preprocessing, attack, provenance
```

- **What** is published is `models_for_experiments/manifest.csv`, so run it after a zoo
  rebuild. The pass skips if `zoo-apply` is running.
- **Only `state_dict_ema`**: blessing and every AutoAttack score are measured on the EMA
  weights. A checkpoint without them fails the run; there is no fallback to `state_dict`.
- **Incremental**: `metadata.json` records the source's `hashes.file_key`. Only new or
  replaced checkpoints are re-exported, and `upload_large_folder` sends only what the Hub
  lacks. It is resumable. Its state lives in `<mirror>/.cache/huggingface/`, so leave that
  directory alone.
- **Any failed model blocks the upload** (rc 1, emailed by `ms_run.sh`). Fix it and re-run.
- **Nothing deletes.** A model that left the zoo is reported as `ORPHAN` and stays, both in
  the mirror and on the Hub. To remove one by hand:
  `HfApi().delete_folder(path_in_repo="<repo_path>", repo_id="BrainsAndMachinesLab/robustness_models")`.
- **`hf_excludes.csv`** (`pattern,reason`, fnmatch on the model *name*) keeps a zoo model off
  the Hub while leaving it in the zoo. Today that is the 12 collapsed or gradient-masked runs
  from `aa_sweep/sweep_excludes.csv`. An excluded model is never exported or indexed. Because
  the upload sends the whole mirror, `--upload` refuses while an excluded model still has a
  mirror dir: stage that dir under `pending_deletion/` and delete it from the Hub first.
  The 8 that were already published were removed on 2026-10-15 (Hub commit `6d9b5b47bb`).
- **Quota**: a free org gets 100 GB of private storage, and each model is ~0.35 GB. A
  re-exported model keeps its old version in the repo history, and that counts too. Making
  the repo public removes the cap.

One-time setup:
1. An org admin gives you the **write** role in `BrainsAndMachinesLab`.
2. Create a token with write access to that org's repos.
3. Run `hf auth login` on Botero.

### Verifying the Hub: `verify_hf`

```bash
python -m model_store.verify_hf                      # Hub check: ~1 min once the hash cache is warm
python -m model_store.verify_hf --forward --out-md /tmp/list.md   # + forward pass, ~5 s/model on the 4090
```

The **Hub check** makes one `list_repo_tree` call and downloads nothing. For each model it
requires:

- the Hub `model.safetensors` LFS sha256 equals the mirror file's sha256 and its
  `metadata.json` `weights.sha256`;
- the Hub `metadata.json` blob equals the mirror copy;
- `source.path` / `source.sha256` are the zoo target and its sha256.

An excluded model on the Hub, or a Hub dir that no zoo row expects, is also a failure.

The **forward check** builds the model once and loads the checkpoint's `state_dict_ema`,
then the published safetensors (`strict=True`). It pushes the same seeded batch through
both and requires bitwise-equal logits.

The report (`logs/reorg/hf_verify.csv`, plus `--out-md`) is the model list: epoch, AA clean
accuracy, full-val top-1, AA at the trained threat, HF status, Hub sha256, and the checks.
Re-exporting an unchanged checkpoint can change the safetensors bytes, because the header
metadata order is not stable. The tensors stay identical, and the forward check is what
proves it.

### Weekly upload proposals: `hf_proposal`

Route 2 ends with `python -m model_store.hf_proposal propose`. If any non-excluded zoo model's
Hub copy is missing or stale, it writes `logs/reorg/hf_proposals/HF-<N>.csv/.json` and mails
**"[ares] HF upload proposal #N"**. The mail lists each model's epoch, clean, val, AA and
flags (AA < 10, AA missing, AA rows from another epoch). A newer proposal supersedes an
older open one. A failure in this step never fails the sync.

**Only models whose AutoAttack sweep is complete on Botero are proposed.** The check is
the full final_eval grid (linf/l2/l1 × `final_eval_aa_eps_inputs` × each of
`final_eval_aa_checkpoint_kinds` whose checkpoint is in the dir), using the same rule as
`slurm_job_manager.reopen_eval`. Models that fail it are held. The weekly backup can copy
a model while its in-job sweep is still running, so its CSVs only arrive with a later
sync. Held models are listed in the mail (and in the log, `[hf-proposal] HELD …`), and
they are proposed once the CSVs arrive. If every candidate is held, no proposal is
written. A model in `aa_sweep/sweep_excludes.csv` never completes its sweep, so it stays
held unless it is also in `hf_excludes.csv` (today all of them are).

**Nothing uploads until you approve a mail by number.** Tell Claude Code "approved mail #N",
or run:

```bash
python -m model_store.hf_proposal status
python -m model_store.hf_proposal approve N
```

`approve` refuses unless every pinned checkpoint (path, file_key or sha256) is still the
one that was mailed and its AA sweep is still complete. The second check also refuses
proposals mailed before the gate existed. It then exports and uploads exactly those models, runs
`verify_hf --forward` on them, and marks the proposal `uploaded` (or `failed`, which can be
approved again).

### A subset repo: the adversarial paper's models

Hugging Face sets visibility per repo, so a set of models meant to go public on its own
(a paper's models) gets **its own repo and its own mirror**. `--models-json` takes a
`models_*.json` list from `epsilon_bounded_contstim/model_zoo/` and publishes only those
models. It refuses to run in three cases: a listed model is not in the zoo, it is in
`hf_excludes.csv`, or its pinned `checkpoint` is not the file the zoo now blesses. It also
refuses the default `--mirror`/`--repo`, whose index it would shrink. The model card
describes only the methods, norms and archs the subset holds. `--card-intro FILE` adds a
paragraph under the title, for the citation and license.

```bash
J=~/Documents/epsilon_bounded_contstim/model_zoo/models_exp6_22.json   # 2 baselines + madry l2/linf
python -m model_store.hf_export --models-json $J \
    --mirror /mnt/data4t/hf_adversarial_paper_models \
    --repo BrainsAndMachinesLab/adversarial-paper-models               # dry run; then --apply --upload
python -m model_store.verify_hf --models-json $J --forward \
    --mirror /mnt/data4t/hf_adversarial_paper_models \
    --repo BrainsAndMachinesLab/adversarial-paper-models               # report: logs/reorg/hf_verify_<json stem>.csv
```

The upload creates the repo **private**. To publish after the paper is out, use Settings →
Change visibility on the Hub, or
`HfApi().update_repo_settings("BrainsAndMachinesLab/adversarial-paper-models", private=False)`.
Nothing is re-uploaded, and a later re-run never makes it private again. The weekly
`hf_proposal` flow uses the default mirror and repo, so it never touches this repo; it
changes only when you re-run the command above.

## Tests

```bash
/home/tomer_a/miniconda3/envs/ares/bin/python -m pytest model_store/tests/ -q
```
