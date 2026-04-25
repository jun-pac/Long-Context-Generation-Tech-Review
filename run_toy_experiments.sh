#!/bin/bash
#SBATCH -J longcontext
#SBATCH -p gpuA100x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH -t 4:00:00
#SBATCH -A bffb-delta-gpu
#SBATCH -o /work/hdd/bffb/%u/slurm_logs/%x-%j.out

set -euo pipefail

# ---- paths (edit if you want nvme instead of hdd) ----
BASE=/work/hdd/bffb/$USER
LOGDIR=$BASE/slurm_logs
HF_HOME=$BASE/hf
OUTDIR=$BASE/toy_experiments

mkdir -p "$LOGDIR" "$HF_HOME" "$OUTDIR"

export HF_HOME
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets
export XDG_CACHE_HOME=$HF_HOME/xdg
mkdir -p "$TRANSFORMERS_CACHE" "$HF_DATASETS_CACHE" "$XDG_CACHE_HOME"

# ---- go to your repo ----
cd /u/spark35/SLM_LM

TEACHER_MODEL_TAG="72B"
LM_MODEL_TAG="7B"
SLM_MODEL_TAG="1.5B"
HIDDEN_DIM=400

TLM="Qwen/Qwen2.5-${TEACHER_MODEL_TAG}-Instruct"
LM="Qwen/Qwen2.5-${LM_MODEL_TAG}-Instruct"
SLM="Qwen/Qwen2.5-${SLM_MODEL_TAG}-Instruct"

SPLIT="validation"

MAX_NEW=128
SAMPLE="--sample 100" 
LAMBDA=0.7
BENCH="hotpotqa"
DOC_NUMBER=160
MODE="blockattention"  # e.g. teacher, pced, slm_lm, blockattention

SINGLE_DECODING="manual"  # set "manual" to use step-by-step decoding

OUTFILE="$OUTDIR"

LM_TAG="${LM//\//_}"
SLM_TAG="${SLM//\//_}"


# RESULT="./Toy_experiment/260425-TOY-${BENCH}-${LM_MODEL_TAG}-${SLM_MODEL_TAG}-${MODE}-${DOC_NUMBER}-teacher7B.txt"
# RESULT="./Toy_experiment/260425-TOY-${BENCH}-${LM_MODEL_TAG}-${SLM_MODEL_TAG}-${MODE}-${DOC_NUMBER}-weighted-sum-0.7.txt"
# RESULT="./Toy_experiment/260425-TOY-${BENCH}-${LM_MODEL_TAG}-${SLM_MODEL_TAG}-${MODE}-${DOC_NUMBER}-weighted-sum-0.5.txt"
# RESULT="./Toy_experiment/260425-TOY-${BENCH}-${LM_MODEL_TAG}-${SLM_MODEL_TAG}-${MODE}-${DOC_NUMBER}-pced.txt"
RESULT="./Toy_experiment/260425-TOY-${BENCH}-${LM_MODEL_TAG}-${SLM_MODEL_TAG}-${MODE}-${DOC_NUMBER}-blockattention2.txt"


WEIGHT_PATH=""

export PYTHONUNBUFFERED=1
exec > >(tee -a "$RESULT") 2>&1


source /u/spark35/.venvs/slm_lm/bin/activate
echo "[Info] SLURM provided CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

LOAD_WEIGHT_ARGS=()
if [[ -n "${WEIGHT_PATH:-}" ]]; then
  LOAD_WEIGHT_ARGS=(--load-weight "$WEIGHT_PATH")
fi

python Toy_experiment/run_toy_experiments.py \
  --dataset "$BENCH"\
  --doc-number "$DOC_NUMBER"\
  --lm-model "$LM" \
  --slm-model "$SLM" \
  --split "$SPLIT" \
  $SAMPLE \
  --max-new-tokens "$MAX_NEW" \
  --fusion-mode weighted_sum \
  "${LOAD_WEIGHT_ARGS[@]}" \
  --lambda-weight "$LAMBDA" \
  --placement-strategy auto_disjoint \
  --lm-device-map "balanced_low_0" \
  --slm-device-map "balanced_low_0" \
  --teacher-device-map "balanced_low_0" \
  --cache-dir "$HF_HOME" \
  --modes "$MODE" \
  --retriever "BM25" \
  --max-corpus-examples 5000 \
  --single-model-decoding "$SINGLE_DECODING" 







