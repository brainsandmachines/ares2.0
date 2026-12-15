#!/bin/bash
# Full 50k-image AutoAttack (standard) for the 20 contstim Exp 6 Madry models
# (epsilon_bounded_contstim/model_zoo/models_exp6_22.json, baselines skipped): one array task =
# one GPU = one model, at its trained norm/eps, on the checkpoint kind the zoo JSON pins.
# Row N of data_analysis/fullval/exp6_manifest.tsv (after the header) is array task N.
#
# Driver: data_analysis/autoattack_fullval_eval.py. It writes one row per 2,500-image chunk to
# <model dir>/autoattack_fullval_chunks[_<kind>].csv and skips finished chunks, so a task that hits
# the time limit or gets scancelled is resumed by resubmitting the same index:
#
#   sbatch sbatches/aa_fullval_exp6.sbatch                    # all 20 (5 at a time)
#   sbatch --array=6 sbatches/aa_fullval_exp6.sbatch          # resume / rerun one model
#   sbatch --array=6 --export=ALL,FULLVAL_EXTRA_ARGS=--indices-from-selection sbatches/aa_fullval_exp6.sbatch
#                                                             # equivalence check vs the 1024 sweep row
#   sbatch --array=6 --export=ALL,FULLVAL_EXTRA_ARGS="--max-chunks 1" sbatches/aa_fullval_exp6.sbatch
#                                                             # smoke test: one chunk
#
# Partition/constraint/exclude as slurm_job_manager/slurm/manager_eval_main.sbatch: `main --gpus=1`
# is rerouted to `gpu` (max 5 GPUs/user, shared with sjm-eval and pe_*), >=24GB cards only, no
# *-pheno-* nodes, no dt-3090-01 / cs-3090-01 (no /groups mount).
#
# Cost (measured 2026-12-15): the trained cell takes ~2.3-2.7h per 1024 images at bsz 128 on a 48GB
# card, so ~110-130 GPU-h per model (~6h per 2,500-image chunk). Hence the 7-day limit: a model
# finishes inside one job; one that does not resumes at its next chunk on resubmit.
#
#SBATCH --job-name=aa-fullval
#SBATCH --partition=main
#SBATCH --gpus=1
#SBATCH --constraint="rtx_3090|rtx_4090|rtx_6000|rtx_pro_6000"
#SBATCH --exclude=cs-pheno-[01-12],ise-pheno-[01-12],dt-3090-01,cs-3090-01
#SBATCH --array=1-20%5
#SBATCH --time=7-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=ashtomer@post.bgu.ac.il
#SBATCH --output=/home/ashtomer/projects/ares/outs/aa_fullval/%A_%a.out
set -uo pipefail

REPO="${REPO_ROOT:-/home/ashtomer/projects/ares}"
cd "$REPO" || exit 1
MANIFEST="${FULLVAL_MANIFEST:-$REPO/data_analysis/fullval/exp6_manifest.tsv}"
VAL_DIR="${VAL_DIR:-/groups/golan_neurogroup/bml_group/datasets/imagenet/val}"
IDX="${SLURM_ARRAY_TASK_ID:?run as an array task}"

echo "[aa_fullval] task=${SLURM_ARRAY_JOB_ID:-?}_${IDX} job=${SLURM_JOB_ID:-?} part=${SLURM_JOB_PARTITION:-?} host=$(hostname)"

line="$(tail -n +2 "$MANIFEST" | sed -n "${IDX}p")"
if [[ -z "$line" ]]; then
    echo "[ERROR] no manifest row ${IDX} in ${MANIFEST}" >&2
    exit 2
fi
IFS=$'\t' read -r NAME MODEL_DIR _BOTERO_DIR KIND CKPT_FILE NORM EPS <<<"$line"
echo "[aa_fullval] model=${NAME} dir=${MODEL_DIR} kind=${KIND} file=${CKPT_FILE} norm=${NORM} eps=${EPS}"
if [[ ! -f "${MODEL_DIR}/${CKPT_FILE}" ]]; then
    echo "[ERROR] checkpoint missing: ${MODEL_DIR}/${CKPT_FILE}" >&2
    exit 1
fi

GPU_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
if [[ -z "${GPU_TOTAL}" || "${GPU_TOTAL}" -lt 20000 ]]; then
    echo "[ERROR] GPU on $(hostname) has ${GPU_TOTAL:-unknown} MB < 20000 MB" >&2
    exit 1
fi
if [[ ! -d "$VAL_DIR" ]]; then
    echo "[ERROR] ImageNet val dir is not available on host $(hostname): $VAL_DIR" >&2
    exit 1
fi
# 128 on >=45GB cards; 64 on 24GB ones. The 1024 sweep uses 32 there, but AA's Square stage runs a
# fixed number of steps per batch, so 32 made a 4090 ~30h/model, at 9GB of 24GB used (2026-12-15).
# An OOM batch is split in half and retried (run_autoattack_with_fallback), and batch size never
# changes which images are attacked or how, so chunks run at different sizes stay comparable.
if (( GPU_TOTAL >= 45000 )); then BSZ="${FULLVAL_BATCH_SIZE:-128}"; else BSZ="${FULLVAL_BATCH_SIZE:-64}"; fi

source "$REPO/sbatches/train_launcher_lib.sh"
module load anaconda
source activate "$(select_train_env "$GPU_TOTAL")"
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
echo "[aa_fullval] gpu=${GPU_TOTAL}MB bsz=${BSZ} extra=${FULLVAL_EXTRA_ARGS:-}"

# Time limit / scancel: --signal delivers TERM ~120s early to this shell. Kill the driver; every
# finished chunk is already on disk, so resubmitting this index resumes at the next chunk.
CHILD=""
on_term() {
    [[ -n "$CHILD" ]] && kill -TERM "$CHILD" 2>/dev/null && wait "$CHILD" 2>/dev/null
    echo "[aa_fullval] TERM: stopped; resubmit with --array=${IDX} to resume"
    exit 143
}
trap on_term TERM

# shellcheck disable=SC2086  # FULLVAL_EXTRA_ARGS is a word list on purpose
python data_analysis/autoattack_fullval_eval.py \
    --model-dir "$MODEL_DIR" \
    --checkpoint-kind "$KIND" \
    --norm "$NORM" \
    --eps-input "$EPS" \
    --model-name "$NAME" \
    --val-dir "$VAL_DIR" \
    --batch-size "$BSZ" \
    --num-workers "${FULLVAL_NUM_WORKERS:-6}" \
    ${FULLVAL_EXTRA_ARGS:-} &
CHILD=$!
wait "$CHILD"
rc=$?
CHILD=""
echo "[aa_fullval] exit ${rc}"
exit "$rc"
