#!/bin/sh
#PBS -N 0296_gated_attn
##PBS -v RTYPE=rt_HG  # Note: this is overridden by -v from submit_runs.sh
#PBS -l select=1
#PBS -l walltime=24:00:00
#PBS -P gcg51557
#PBS -S /bin/bash
#PBS -l select=1:ngpus=2
#PBS -q R9920261000

# cd ${PBS_O_WORKDIR}

nvidia-smi

if [ -f /etc/profile.d/modules.sh ]; then
    source /etc/profile.d/modules.sh
    module load cuda/12.6/12.6.1
fi

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
DRY_RUN=${DRY_RUN:-0}
TASK_INDEX=${PBS_ARRAY_INDEX:-${PBS_ARRAYID:-${TASK_INDEX:-}}}

if [ -n "${PBS_O_WORKDIR:-}" ]; then
    PROJECT_ROOT="${PBS_O_WORKDIR}"
else
    PROJECT_ROOT=$(CDPATH= cd -- "${SCRIPT_DIR}/../.." && pwd)
fi

cd "${PROJECT_ROOT}"
VENV_ACTIVATE="${PROJECT_ROOT}/.venv/bin/activate"

if [ ! -f "${VENV_ACTIVATE}" ]; then
    printf '%s\n' "Error: expected local virtualenv at ${VENV_ACTIVATE}. Create it with 'uv venv' and 'uv sync' as described in README.md." >&2
    exit 1
fi

. "${VENV_ACTIVATE}"

get_lr() {
    MODEL=$1
    METHOD=$2
    LR=""

    case "$MODEL" in
        Llama-1B)
            case "$METHOD" in
                single_one|single_all_random|single_one_template_per_batch|single_all_templates_per_batch) LR="5e-5" ;;
                coin) LR="7e-5" ;;
                ppcl) LR="2e-5" ;;
            esac
            ;;
        Qwen-1B)
            case "$METHOD" in
                single_one|single_all_random|single_one_template_per_batch|single_all_templates_per_batch) LR="3e-5" ;;
                coin) LR="5e-5" ;;
                ppcl) LR="2e-5" ;;
            esac
            ;;
        Llama-8B)
            case "$METHOD" in
                single_one|single_all_random|single_one_template_per_batch|single_all_templates_per_batch) LR="2e-5" ;;
                coin) LR="2e-5" ;;
                ppcl) LR="2e-5" ;;
            esac
            ;;
        Qwen-8B)
            case "$METHOD" in
                single_one|single_all_random|single_one_template_per_batch|single_all_templates_per_batch) LR="2e-5" ;;
                coin) LR="2e-5" ;;
                ppcl) LR="2e-5" ;;
            esac
            ;;
    esac

    printf '%s\n' "$LR"
}

#RUN_MATRIX=$(cat <<'EOF'
#Llama-8B|single_one|1
#Llama-8B|single_all_random|1
#Llama-8B|single_one_template_per_batch|1
#Llama-8B|single_all_templates_per_batch|1
#Llama-8B|coin|1
#Qwen-8B|single_one|1
#Qwen-8B|single_all_random|1
#Qwen-8B|single_one_template_per_batch|1
#Qwen-8B|single_all_templates_per_batch|1
#Qwen-8B|coin|1
#Llama-1B|single_one|0
#Llama-1B|single_all_random|0
#Llama-1B|single_one_template_per_batch|0
#Llama-1B|single_all_templates_per_batch|0
#Llama-1B|coin|0
#Qwen-1B|single_one|0
#Qwen-1B|single_all_random|0
#Qwen-1B|single_one_template_per_batch|0
#Qwen-1B|single_all_templates_per_batch|0
#Qwen-1B|coin|0
#EOF
#)

RUN_MATRIX=$(cat <<'EOF'
Llama-8B|single_one|1
Llama-8B|single_all_random|1
Llama-8B|single_one_template_per_batch|1
Llama-8B|single_all_templates_per_batch|1
Llama-8B|coin|1
Qwen-8B|single_one|1
Qwen-8B|single_all_random|1
Qwen-8B|single_one_template_per_batch|1
Qwen-8B|single_all_templates_per_batch|1
Qwen-8B|coin|1
EOF
)


if [ -z "$TASK_INDEX" ]; then
    printf '%s\n' "Error: no TASK_INDEX found. Submit via 'bash scripts/benchmark/submit_runs.sh', or directly with 'qsub -v TASK_INDEX=<n> scripts/benchmark/launch_runs_qsub_array.sh'. For a local dry run use 'TASK_INDEX=<n> DRY_RUN=1 bash scripts/benchmark/launch_runs_qsub_array.sh'." >&2
    exit 1
fi

RUN_SPEC=$(printf '%s\n' "$RUN_MATRIX" | sed -n "${TASK_INDEX}p")
if [ -z "$RUN_SPEC" ]; then
    printf '%s\n' "Error: TASK_INDEX ${TASK_INDEX} is out of range for the 24 configured runs." >&2
    exit 1
fi

IFS='|' read -r MODEL_NAME BATCH_MODE IS_LARGE <<EOF
$RUN_SPEC
EOF

JOB_NAME="${MODEL_NAME}-${BATCH_MODE}"
lr=$(get_lr "$MODEL_NAME" "$BATCH_MODE")

set -- model_name="${MODEL_NAME}" run_name="${JOB_NAME}" batch_mode="${BATCH_MODE}"

if [ "$IS_LARGE" = "1" ]; then
    set -- "$@" lora=1 train_micro_batch_size=32
    NUMGPU=2
else
    NUMGPU=1
fi

if [ "$BATCH_MODE" = "coin" ]; then
    set -- "$@" template_mode=majority
fi

if [ -n "$lr" ]; then
    set -- "$@" optimizer.lr="$lr"
fi

printf 'Array task %s launching %s\n' "$TASK_INDEX" "$JOB_NAME"

if [ "$DRY_RUN" = "1" ]; then
    printf '+'
    for arg in tune run --nnodes $NUMGPU --nproc-per-node 1 src/baselines/baseline_trainer.py --config cfgs/base_config.yaml "$@"; do
        printf ' %s' "$arg"
    done
    printf '\n'
    exit 0
fi

if ! command -v tune >/dev/null 2>&1; then
    printf '%s\n' "Error: 'tune' was not found after activating ${VENV_ACTIVATE}. Rebuild the local .venv with 'uv sync'." >&2
    exit 1
fi

exec tune run --nnodes 1 --nproc-per-node $NUMGPU src/baselines/baseline_trainer.py --config cfgs/base_config.yaml "$@"

