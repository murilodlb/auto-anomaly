#!/usr/bin/env bash
#SBATCH --job-name=auto-anomaly
#SBATCH --partition=gpu-4-h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

# Full 15-category MVTec AD DCAE baseline (defaults: l1, s5, c64, z128, ep150, drop0.1, gfr8, sigma=8.0, top_k=0.01):
# sbatch --export=ALL,CATEGORY=all,SAVE_TIFF=1 test.sh
# sbatch --export=ALL,CATEGORY=carpet,EXTRACTOR=dinov3,LOSS=cosine,NUM_STAGES=3,BASE_CHANNELS=128,LATENT_DIM=64,BATCH_SIZE=16,EPOCHS=100,GAUSSIAN_SIGMA=3.0,TOP_K_PCT=0.001,LOSS_FLOOR=0.0,DINOV3_STRIDE=16,DINOV3_PRUNE_REGISTERS=1,EXP_NAME=carpet_dinov3_cosine_s3_c128_z64 test.sh
# Compare DCAE vs Bottleneck-WTA ConvAE (wta_ae) on carpet at 1024x1024:
# sbatch --export=ALL,CATEGORY=carpet,MODEL=dcae,LOSS=ms_l1_ssim,NUM_STAGES=6,BASE_CHANNELS=64,LATENT_DIM=64,EPOCHS=70,SPATIAL_DROPOUT=0.25,TOP_K_PCT=0.0004,GAUSSIAN_SIGMA=6.0 test.sh
# sbatch --export=ALL,CATEGORY=carpet,MODEL=wta_ae,LOSS=ms_l1_ssim,NUM_STAGES=6,BASE_CHANNELS=64,LATENT_DIM=64,EPOCHS=70,WTA_SPATIAL_WINDOW=4,WTA_LIFETIME_SPARSITY=0.2,WTA_EVAL_SCALE=0.8,TOP_K_PCT=0.0004,GAUSSIAN_SIGMA=6.0 test.sh
# sbatch --export=ALL,CATEGORY=carpet,MODEL=wta_ae,LOSS=l1_ssim,NUM_STAGES=5,BASE_CHANNELS=64,LATENT_DIM=128,EPOCHS=100,WTA_SPATIAL_WINDOW=4,WTA_LIFETIME_SPARSITY=0.1,WTA_EVAL_SCALE=0.8,TOP_K_PCT=0.0005,GAUSSIAN_SIGMA=8.0 test.sh
# sbatch --export=ALL,CATEGORY=carpet,MODEL=wta_ae,LOSS=ms_l1_ssim,NUM_STAGES=6,BASE_CHANNELS=64,LATENT_DIM=128,EPOCHS=80,WTA_SPATIAL_WINDOW=2,WTA_LIFETIME_SPARSITY=0.15,WTA_EVAL_SCALE=0.8,TOP_K_PCT=0.0004,GAUSSIAN_SIGMA=6.0 test.sh
#
# --- MemAE (Memory-Augmented Autoencoder) Presets ---
# 1) Fast 5-category S=5 test (tests if MemAE blocks S=5 defect pass-through on bottle/cable/transistor/metal_nut + carpet):
# for cat in bottle cable transistor metal_nut carpet; do
#     sbatch --export=ALL,CATEGORY="${cat}",MODEL=mem_ae,LOSS=l1,NUM_STAGES=5,BASE_CHANNELS=32,LATENT_DIM=64,EPOCHS=150,SPATIAL_DROPOUT=0.1,DENOISE_PROB=0.5,TEXTURE_DAMPING=0.0,GAUSSIAN_SIGMA=10.0,TOP_K_PCT=0.01,GUIDED_FILTER_RADIUS=8,L1_CHANNEL_MAX_WEIGHT=0.5,CALIB_SPATIAL_SIZE=64,CALIB_SPATIAL_WEIGHT=0.3,CALIB_Z_SHIFT=0.5,MEM_SLOTS=512,MEM_TEMPERATURE=0.1,MEM_SHRINK_THRES=0.0025,MEM_ENTROPY_WEIGHT=0.0002 test.sh
# done
#
# 2) Balanced S=6 (16x16 bottleneck) MemAE on the 5 key categories (stronger global RF + memory projection):
# for cat in bottle cable transistor metal_nut carpet; do
#     sbatch --export=ALL,CATEGORY="${cat}",MODEL=mem_ae,LOSS=l1,NUM_STAGES=6,BASE_CHANNELS=32,LATENT_DIM=64,EPOCHS=150,SPATIAL_DROPOUT=0.1,DENOISE_PROB=0.5,TEXTURE_DAMPING=0.0,GAUSSIAN_SIGMA=10.0,TOP_K_PCT=0.01,GUIDED_FILTER_RADIUS=8,L1_CHANNEL_MAX_WEIGHT=0.5,CALIB_SPATIAL_SIZE=64,CALIB_SPATIAL_WEIGHT=0.3,CALIB_Z_SHIFT=0.5,MEM_SLOTS=512,MEM_TEMPERATURE=0.1,MEM_SHRINK_THRES=0.0025,MEM_ENTROPY_WEIGHT=0.0002 test.sh
# done
#
# 3) Stricter bottleneck memory (K=256, sharper tau=0.08, higher shrinkage=0.005) for hard structural pass-through (bottle/cable):
# for cat in bottle cable; do
#     sbatch --export=ALL,CATEGORY="${cat}",MODEL=mem_ae,LOSS=l1,NUM_STAGES=5,BASE_CHANNELS=32,LATENT_DIM=64,EPOCHS=150,SPATIAL_DROPOUT=0.1,DENOISE_PROB=0.5,TEXTURE_DAMPING=0.0,GAUSSIAN_SIGMA=10.0,TOP_K_PCT=0.01,GUIDED_FILTER_RADIUS=8,L1_CHANNEL_MAX_WEIGHT=0.5,CALIB_SPATIAL_SIZE=64,CALIB_SPATIAL_WEIGHT=0.3,CALIB_Z_SHIFT=0.5,MEM_SLOTS=256,MEM_TEMPERATURE=0.08,MEM_SHRINK_THRES=0.005,MEM_ENTROPY_WEIGHT=0.0005 test.sh
# done
#
# 4) Full 15-category MemAE benchmark (run only if Preset 1 or 2 beats S=5 DCAE on bottle/cable/transistor):
# sbatch --export=ALL,CATEGORY=all,MODEL=mem_ae,LOSS=l1,NUM_STAGES=6,BASE_CHANNELS=32,LATENT_DIM=64,EPOCHS=150,SPATIAL_DROPOUT=0.1,DENOISE_PROB=0.5,TEXTURE_DAMPING=0.0,GAUSSIAN_SIGMA=10.0,TOP_K_PCT=0.01,GUIDED_FILTER_RADIUS=8,L1_CHANNEL_MAX_WEIGHT=0.5,CALIB_SPATIAL_SIZE=64,CALIB_SPATIAL_WEIGHT=0.3,CALIB_Z_SHIFT=0.5,MEM_SLOTS=512,MEM_TEMPERATURE=0.1,MEM_SHRINK_THRES=0.0025,MEM_ENTROPY_WEIGHT=0.0002,SAVE_TIFF=1 test.sh
#
# 5) Close the N=76 carpet caveat on the restored N=280 split with l1_ssim (compare DCAE vs MemAE):
# sbatch --export=ALL,CATEGORY=carpet,MODEL=dcae,LOSS=l1_ssim,NUM_STAGES=5,BASE_CHANNELS=64,LATENT_DIM=128,EPOCHS=150,SPATIAL_DROPOUT=0.1,DENOISE_PROB=0.5,TEXTURE_DAMPING=2.0,GAUSSIAN_SIGMA=8.0,TOP_K_PCT=0.005,GUIDED_FILTER_RADIUS=8 test.sh
# sbatch --export=ALL,CATEGORY=carpet,MODEL=mem_ae,LOSS=l1_ssim,NUM_STAGES=5,BASE_CHANNELS=32,LATENT_DIM=64,EPOCHS=150,SPATIAL_DROPOUT=0.1,DENOISE_PROB=0.5,TEXTURE_DAMPING=2.0,GAUSSIAN_SIGMA=8.0,TOP_K_PCT=0.005,GUIDED_FILTER_RADIUS=8,MEM_SLOTS=512,MEM_TEMPERATURE=0.1,MEM_SHRINK_THRES=0.0025,MEM_ENTROPY_WEIGHT=0.0002 test.sh

set -euo pipefail

mkdir -p logs results

echo "============================================================"
echo "Job ID           : ${SLURM_JOB_ID:-local}"
echo "Node             : $(hostname)"
echo "Start Time       : $(date --iso-8601=seconds)"
echo "Working Dir      : $(pwd)"
echo "CPUs Allocated   : ${SLURM_CPUS_PER_TASK:-8}"
echo "============================================================"

nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv

if command -v uv >/dev/null 2>&1 && [[ -f "pyproject.toml" ]]; then
    PYTHON_RUN=(uv run python)
    PYTEST_RUN=(uv run pytest)
elif [[ -f ".venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
    PYTHON_RUN=(python)
    PYTEST_RUN=(pytest)
else
    PYTHON_RUN=(python3)
    PYTEST_RUN=(pytest)
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1

echo "[0/2] Verifying PyTorch CUDA availability..."
"${PYTHON_RUN[@]}" -c "import torch; print(f'torch={torch.__version__} cuda={torch.version.cuda} available={torch.cuda.is_available()}'); assert torch.cuda.is_available(), 'CUDA unavailable in PyTorch; run uv sync to install cu126 wheels compatible with NVIDIA driver 560.x'"

echo "[1/2] Running pipeline smoke tests..."
"${PYTEST_RUN[@]}" -q

# Configurable hyperparameters (override via sbatch --export=ALL,VAR=val)
DATA_DIR="${DATA_DIR:-data}"
CATEGORY="${CATEGORY:-carpet}"
EXTRACTOR="${EXTRACTOR:-raw}"
MODEL="${MODEL:-dcae}"
EPOCHS="${EPOCHS:-150}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LR="${LR:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
LATENT_DIM="${LATENT_DIM:-128}"
BASE_CHANNELS="${BASE_CHANNELS:-64}"
if [[ "${EXTRACTOR}" == "dinov3" ]]; then
    LOSS="${LOSS:-cosine}"
    LOSS_FLOOR="${LOSS_FLOOR:-0.0}"
    NUM_STAGES="${NUM_STAGES:-3}"
    GAUSSIAN_SIGMA="${GAUSSIAN_SIGMA:-3.0}"
else
    LOSS="${LOSS:-l1}"
    LOSS_FLOOR="${LOSS_FLOOR:-0.006}"
    NUM_STAGES="${NUM_STAGES:-5}"
    GAUSSIAN_SIGMA="${GAUSSIAN_SIGMA:-8.0}"
fi
TOP_K_PCT="${TOP_K_PCT:-0.01}"
SPATIAL_DROPOUT="${SPATIAL_DROPOUT:-${DROPOUT:-0.1}}"
DENOISE_PROB="${DENOISE_PROB:-0.5}"
TEXTURE_DAMPING="${TEXTURE_DAMPING:-2.0}"
GUIDED_FILTER_RADIUS="${GUIDED_FILTER_RADIUS:-8}"
GUIDED_FILTER_EPS="${GUIDED_FILTER_EPS:-0.01}"
GRAD_LOSS_WEIGHT="${GRAD_LOSS_WEIGHT:-2.0}"
RIAD_PATCH_SIZES="${RIAD_PATCH_SIZES:-}"
RIAD_NUM_MASKS="${RIAD_NUM_MASKS:-4}"
L1_CHANNEL_MAX_WEIGHT="${L1_CHANNEL_MAX_WEIGHT:-0.5}"
CALIB_SPATIAL_SIZE="${CALIB_SPATIAL_SIZE:-64}"
CALIB_SPATIAL_WEIGHT="${CALIB_SPATIAL_WEIGHT:-0.85}"
CALIB_Z_SHIFT="${CALIB_Z_SHIFT:-0.5}"
LOAD_WEIGHTS="${LOAD_WEIGHTS:-}"
RECALIBRATE="${RECALIBRATE:-0}"
WTA_SPATIAL_WINDOW="${WTA_SPATIAL_WINDOW:-4}"
WTA_LIFETIME_SPARSITY="${WTA_LIFETIME_SPARSITY:-0.2}"
WTA_EVAL_SCALE="${WTA_EVAL_SCALE:-0.8}"
MEM_SLOTS="${MEM_SLOTS:-512}"
MEM_TEMPERATURE="${MEM_TEMPERATURE:-0.1}"
MEM_SHRINK_THRES="${MEM_SHRINK_THRES:-0.0025}"
MEM_ENTROPY_WEIGHT="${MEM_ENTROPY_WEIGHT:-0.0002}"
SAVE_TIFF="${SAVE_TIFF:-0}"
SEED="${SEED:-42}"
NUM_WORKERS="${SLURM_CPUS_PER_TASK:-8}"

CUSTOM_EXP_NAME=0
if [[ -n "${EXP_NAME:-}" ]]; then
    CUSTOM_EXP_NAME=1
fi

RIAD_SUFFIX=""
_riad_arr=()
if [[ -n "${RIAD_PATCH_SIZES}" ]]; then
    read -r -a _riad_arr <<< "${RIAD_PATCH_SIZES}"
    if (( ${#_riad_arr[@]} > 0 )); then
        _riad_joined="$(IFS=-; echo "${_riad_arr[*]}")"
        RIAD_SUFFIX="_riad${_riad_joined}"
    fi
fi

TIFF_SUFFIX=""
if [[ "${SAVE_TIFF}" == "1" ]]; then
    TIFF_SUFFIX="_tiff"
fi
RELOAD_SUFFIX=""
if [[ -n "${LOAD_WEIGHTS}" ]]; then
    if [[ "${RECALIBRATE}" == "1" ]]; then
        RELOAD_SUFFIX="_recal"
    else
        RELOAD_SUFFIX="_reload"
    fi
fi
RES_TAG="fullres"
if [[ "${FULL_RES:-1}" != "1" ]]; then
    RES_TAG="stdres"
fi

LOSS_SUFFIX=""
if [[ "${LOSS}" == "l1_grad" ]]; then
    LOSS_SUFFIX="_gw${GRAD_LOSS_WEIGHT}"
fi

WTA_SUFFIX=""
if [[ "${MODEL}" == "wta_ae" ]]; then
    WTA_SUFFIX="_ww${WTA_SPATIAL_WINDOW}_ws${WTA_LIFETIME_SPARSITY}_we${WTA_EVAL_SCALE}"
fi

MEM_SUFFIX=""
if [[ "${MODEL}" == "mem_ae" ]]; then
    MEM_SUFFIX="_ms${MEM_SLOTS}_mt${MEM_TEMPERATURE}_msh${MEM_SHRINK_THRES}"
fi

DINOV3_SUFFIX=""
if [[ "${EXTRACTOR}" == "dinov3" ]]; then
    if [[ -n "${DINOV3_STRIDE:-}" ]]; then
        DINOV3_SUFFIX+="_st${DINOV3_STRIDE}"
    fi
    if [[ "${DINOV3_PRUNE_REGISTERS:-0}" == "1" ]]; then
        DINOV3_SUFFIX+="_pr"
    fi
fi

HP_SUFFIX="_bs${BATCH_SIZE}_lr${LR}_drop${SPATIAL_DROPOUT}_den${DENOISE_PROB}_sig${GAUSSIAN_SIGMA}_td${TEXTURE_DAMPING}_gfr${GUIDED_FILTER_RADIUS}_gfe${GUIDED_FILTER_EPS}_k${TOP_K_PCT}_lf${LOSS_FLOOR}_cmax${L1_CHANNEL_MAX_WEIGHT}_cs${CALIB_SPATIAL_SIZE}_cw${CALIB_SPATIAL_WEIGHT}_cz${CALIB_Z_SHIFT}${LOSS_SUFFIX}${WTA_SUFFIX}${MEM_SUFFIX}${DINOV3_SUFFIX}${RIAD_SUFFIX}_seed${SEED}${RELOAD_SUFFIX}${TIFF_SUFFIX}"

if [[ "${EXTRACTOR}" == "raw" ]]; then
    EXP_NAME="${EXP_NAME:-${CATEGORY}_${MODEL}_${RES_TAG}_${LOSS}_s${NUM_STAGES}_c${BASE_CHANNELS}_z${LATENT_DIM}_ep${EPOCHS}${HP_SUFFIX}}"
else
    EXP_NAME="${EXP_NAME:-${CATEGORY}_${MODEL}_${RES_TAG}_${EXTRACTOR}_${LOSS}_s${NUM_STAGES}_c${BASE_CHANNELS}_z${LATENT_DIM}_ep${EPOCHS}${HP_SUFFIX}}"
fi

EXTRA_ARGS=()
if [[ "${FULL_RES:-1}" == "1" ]]; then
    EXTRA_ARGS+=(--full-res)
fi
if [[ "${SAVE_TIFF}" == "1" ]]; then
    EXTRA_ARGS+=(--save-tiff)
fi
if (( ${#_riad_arr[@]} > 0 )); then
    EXTRA_ARGS+=(--riad-patch-sizes "${_riad_arr[@]}")
fi
if [[ -n "${LOAD_WEIGHTS}" ]]; then
    EXTRA_ARGS+=(--load-weights "${LOAD_WEIGHTS}")
fi
if [[ "${RECALIBRATE}" == "1" ]]; then
    EXTRA_ARGS+=(--recalibrate)
fi
if [[ "${EXTRACTOR}" == "dinov3" ]]; then
    if [[ -n "${DINOV3_MODEL:-}" ]]; then
        EXTRA_ARGS+=(--dinov3-model "${DINOV3_MODEL}")
    fi
    if [[ -n "${DINOV3_STRIDE:-}" ]]; then
        EXTRA_ARGS+=(--dinov3-stride "${DINOV3_STRIDE}")
    fi
    if [[ -n "${DINOV3_LAYERS:-}" ]]; then
        read -r -a _dinov3_layers_arr <<< "${DINOV3_LAYERS}"
        EXTRA_ARGS+=(--dinov3-layers "${_dinov3_layers_arr[@]}")
    fi
    if [[ "${DINOV3_PRUNE_REGISTERS:-0}" == "1" ]]; then
        EXTRA_ARGS+=(--dinov3-prune-registers)
    fi
    if [[ -n "${DINOV3_MEAN_CENTER_ALPHA:-}" ]]; then
        EXTRA_ARGS+=(--dinov3-mean-center-alpha "${DINOV3_MEAN_CENTER_ALPHA}")
    fi
    if [[ -n "${DINOV3_TARGET_SHORT_EDGE:-}" ]]; then
        EXTRA_ARGS+=(--dinov3-target-short-edge "${DINOV3_TARGET_SHORT_EDGE}")
    fi
    if [[ "${DINOV3_PLAIN_LAST_HIDDEN_STATE:-0}" == "1" ]]; then
        EXTRA_ARGS+=(--dinov3-plain-last-hidden-state)
    fi
fi

if [[ "${CUSTOM_EXP_NAME}" == "1" ]]; then
    if [[ "${EXP_NAME}" =~ (^|[_-])drop([0-9]+(\.[0-9]+)?)($|[_-]) ]]; then
        _name_drop="${BASH_REMATCH[2]}"
        if awk -v a="${_name_drop}" -v b="${SPATIAL_DROPOUT}" 'BEGIN { d = a - b; if (d < 0) d = -d; exit !(d > 1e-9) }'; then
            echo "[WARN] Custom EXP_NAME '${EXP_NAME}' encodes drop=${_name_drop}, but resolved SPATIAL_DROPOUT=${SPATIAL_DROPOUT}!"
        fi
    fi
    if [[ "${EXP_NAME}" =~ (^|[_-])ep([0-9]+)($|[_-]) ]]; then
        _name_ep="${BASH_REMATCH[2]}"
        if awk -v a="${_name_ep}" -v b="${EPOCHS}" 'BEGIN { exit !(a != b) }'; then
            echo "[WARN] Custom EXP_NAME '${EXP_NAME}' encodes ep=${_name_ep}, but resolved EPOCHS=${EPOCHS}!"
        fi
    fi
fi

echo "------------------------------------------------------------"
echo "Resolved Experiment Configuration:"
echo "  EXP_NAME             : ${EXP_NAME}"
echo "  CATEGORY             : ${CATEGORY}"
echo "  MODEL / EXTRACTOR    : ${MODEL} / ${EXTRACTOR}"
echo "  LOSS / LOSS_FLOOR    : ${LOSS} / ${LOSS_FLOOR}"
echo "  ARCH (S / C / Z)     : ${NUM_STAGES} / ${BASE_CHANNELS} / ${LATENT_DIM}"
echo "  EPOCHS / BATCH_SIZE  : ${EPOCHS} / ${BATCH_SIZE}"
echo "  SPATIAL_DROPOUT      : ${SPATIAL_DROPOUT}"
echo "  DENOISE_PROB         : ${DENOISE_PROB}"
echo "  GAUSSIAN_SIGMA       : ${GAUSSIAN_SIGMA}"
echo "  TEXTURE_DAMPING      : ${TEXTURE_DAMPING}"
echo "  TOP_K_PCT            : ${TOP_K_PCT}"
echo "  GUIDED_FILTER_RADIUS : ${GUIDED_FILTER_RADIUS} (eps=${GUIDED_FILTER_EPS})"
echo "  GRAD_LOSS_WEIGHT     : ${GRAD_LOSS_WEIGHT}"
echo "  RIAD_PATCH_SIZES     : ${RIAD_PATCH_SIZES:-disabled} (masks=${RIAD_NUM_MASKS})"
echo "  L1_CH_MAX_WEIGHT     : ${L1_CHANNEL_MAX_WEIGHT}"
echo "  CALIB (S / W / ZSh)  : ${CALIB_SPATIAL_SIZE} / ${CALIB_SPATIAL_WEIGHT} / ${CALIB_Z_SHIFT}"
if [[ "${MODEL}" == "mem_ae" ]]; then
    echo "  MEM (K/Tau/Shr/Ent)  : ${MEM_SLOTS} / ${MEM_TEMPERATURE} / ${MEM_SHRINK_THRES} / ${MEM_ENTROPY_WEIGHT}"
fi
echo "  LOAD_WEIGHTS / RECAL : ${LOAD_WEIGHTS:-none} / ${RECALIBRATE}"
echo "  SAVE_TIFF / SEED     : ${SAVE_TIFF} / ${SEED}"
echo "------------------------------------------------------------"

echo "[2/2] Launching Experiment: ${EXP_NAME} (Category: ${CATEGORY}, Model: ${MODEL}, Extractor: ${EXTRACTOR})"
"${PYTHON_RUN[@]}" -m src \
    --data-dir "${DATA_DIR}" \
    --category "${CATEGORY}" \
    --extractor "${EXTRACTOR}" \
    --model "${MODEL}" \
    --epochs "${EPOCHS}" \
    --batch-size "${BATCH_SIZE}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --latent-dim "${LATENT_DIM}" \
    --base-channels "${BASE_CHANNELS}" \
    --num-stages "${NUM_STAGES}" \
    --gaussian-sigma "${GAUSSIAN_SIGMA}" \
    --top-k-pct "${TOP_K_PCT}" \
    --loss "${LOSS}" \
    --spatial-dropout "${SPATIAL_DROPOUT}" \
    --denoise-prob "${DENOISE_PROB}" \
    --texture-damping "${TEXTURE_DAMPING}" \
    --loss-floor "${LOSS_FLOOR}" \
    --guided-filter-radius "${GUIDED_FILTER_RADIUS}" \
    --guided-filter-eps "${GUIDED_FILTER_EPS}" \
    --grad-loss-weight "${GRAD_LOSS_WEIGHT}" \
    --riad-num-masks "${RIAD_NUM_MASKS}" \
    --l1-channel-max-weight "${L1_CHANNEL_MAX_WEIGHT}" \
    --calib-spatial-size "${CALIB_SPATIAL_SIZE}" \
    --calib-spatial-weight "${CALIB_SPATIAL_WEIGHT}" \
    --calib-z-shift "${CALIB_Z_SHIFT}" \
    --wta-spatial-window "${WTA_SPATIAL_WINDOW}" \
    --wta-lifetime-sparsity "${WTA_LIFETIME_SPARSITY}" \
    --wta-eval-scale "${WTA_EVAL_SCALE}" \
    --mem-slots "${MEM_SLOTS}" \
    --mem-temperature "${MEM_TEMPERATURE}" \
    --mem-shrink-thres "${MEM_SHRINK_THRES}" \
    --mem-entropy-weight "${MEM_ENTROPY_WEIGHT}" \
    --num-workers "${NUM_WORKERS}" \
    --output "${EXP_NAME}" \
    --device cuda \
    --seed "${SEED}" \
    "${EXTRA_ARGS[@]}"

echo "============================================================"
echo "Finished at      : $(date --iso-8601=seconds)"
echo "============================================================"
