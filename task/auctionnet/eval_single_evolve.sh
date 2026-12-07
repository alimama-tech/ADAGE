#!/bin/bash
# ============================================================
# Parallel evaluation of one checkpoint across multiple budget rates.
#
# Every budget_rate runs as a background job on its own device, using
# eval_auctionnet.py (which loads the model through GraphExecutor).
# ============================================================

cleanup() {
    echo -e "\n[!] Termination signal received, killing background jobs..."
    kill $(jobs -p) 2>/dev/null
    wait
    echo "[!] Cleanup done, exiting."
    exit 1
}
trap cleanup SIGINT SIGTERM

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- Defaults ----------
CHECKPOINT=""
BLUEPRINT=""
BUDGET_RATES_STR="1.0"
DEVICES_STR=""
TARGET_RETURN=""
SCALE=""
DATA_PATH=""
CUSTOM_RESULT_DIR=""

# ---------- Parse command line arguments ----------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint)     CHECKPOINT="$2"; shift 2 ;;
        --blueprint)      BLUEPRINT="$2"; shift 2 ;;
        --budget_rates)   BUDGET_RATES_STR="$2"; shift 2 ;;
        --devices)        DEVICES_STR="$2"; shift 2 ;;
        --target_return)  TARGET_RETURN="$2"; shift 2 ;;
        --scale)          SCALE="$2"; shift 2 ;;
        --data)           DATA_PATH="$2"; shift 2 ;;
        --result_dir)     CUSTOM_RESULT_DIR="$2"; shift 2 ;;
        *)                echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [ -z "$CHECKPOINT" ]; then
    echo "Error: --checkpoint is required"
    echo "Usage: bash eval_single_evolve.sh --checkpoint path/to/combined_seed_1.pt [--blueprint path/to/blueprint.json]"
    exit 1
fi

if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: checkpoint not found: $CHECKPOINT"
    exit 1
fi

# The runner passes its own interpreter. Use it for helper commands too.
PYTHON_BIN="${PYTHON:-$(command -v python || command -v python3 || true)}"
if [ -z "$PYTHON_BIN" ]; then
    echo "Error: no Python interpreter found (set PYTHON=/path/to/python)" >&2
    exit 1
fi

# Auto-detect devices if not specified
if [ -z "$DEVICES_STR" ]; then
    DEVICES_STR=$("$PYTHON_BIN" -c "
import subprocess
result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
    capture_output=True, text=True, timeout=10)
gpus = []
for line in result.stdout.strip().split('\n'):
    parts = line.strip().split(',')
    if len(parts) == 2:
        idx, free = int(parts[0].strip()), int(parts[1].strip())
        if free >= 4000:
            gpus.append(f'cuda:{idx}')
print(' '.join(gpus[:5]))
" 2>/dev/null || echo "")
fi

# Nothing usable was detected (no nvidia-smi, or every GPU is busy): fall back
# to a single device.  Leaving DEVICES_STR empty would make NUM_DEVICES zero
# and turn the round-robin below into a division by zero.
if [ -z "${DEVICES_STR// /}" ]; then
    if "$PYTHON_BIN" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        DEVICES_STR="cuda:0"
    else
        DEVICES_STR="cpu"
    fi
    echo "No free GPU detected, falling back to: $DEVICES_STR"
fi

read -ra BUDGET_RATES <<< "$BUDGET_RATES_STR"
read -ra DEVICES <<< "$DEVICES_STR"

NUM_RATES=${#BUDGET_RATES[@]}
NUM_DEVICES=${#DEVICES[@]}

if [ "$NUM_RATES" -gt "$NUM_DEVICES" ]; then
    echo "Warning: ${NUM_RATES} budget_rates exceed ${NUM_DEVICES} devices, some jobs will share a device"
fi

# ---------- Resolve paths ----------
CKPT_DIR="$(dirname "$CHECKPOINT")"
CKPT_NAME="$(basename "$CHECKPOINT" .pt)"
EXPERIMENT_NAME="$(basename "$CKPT_DIR")"

# Auto-detect blueprint from param.json if not specified
if [ -z "$BLUEPRINT" ]; then
    PARAM_JSON="$CKPT_DIR/param.json"
    if [ -f "$PARAM_JSON" ]; then
        BLUEPRINT=$("$PYTHON_BIN" -c 'import json, sys; print(json.load(open(sys.argv[1])).get("blueprint") or "")' "$PARAM_JSON" 2>/dev/null || echo "")
    fi
    if [ -z "$BLUEPRINT" ]; then
        echo "Error: cannot auto-detect the blueprint path, pass --blueprint explicitly"
        exit 1
    fi
fi

# ---------- Result directory ----------
if [ -n "$CUSTOM_RESULT_DIR" ]; then
    RESULT_DIR="$CUSTOM_RESULT_DIR"
else
    RESULT_DIR="$CKPT_DIR/eval_results/${CKPT_NAME}"
fi
mkdir -p "$RESULT_DIR"

# ---------- Print configuration ----------
echo "============================================"
echo "  eval_single_evolve.sh — GraphExecutor eval"
echo "============================================"
echo "Checkpoint   : $CHECKPOINT"
echo "Blueprint    : $BLUEPRINT"
echo "Experiment   : $EXPERIMENT_NAME"
echo "Result dir   : $RESULT_DIR"
echo "Budget rates : ${BUDGET_RATES[*]}"
echo "Devices      : ${DEVICES[*]:0:$NUM_RATES}"
if [ -n "$TARGET_RETURN" ]; then
    echo "Target return: $TARGET_RETURN (override)"
fi
echo "============================================"
echo ""

# ---------- Launch evaluations in parallel ----------
PIDS=()
LOG_FILES=()

EVAL_SCRIPT="$SCRIPT_DIR/eval_auctionnet.py"

if ! "$PYTHON_BIN" -c "import numpy, torch" 2>/dev/null; then
    echo "Error: $PYTHON_BIN cannot import numpy/torch — wrong interpreter?" >&2
    echo "       set PYTHON=/path/to/venv/bin/python" >&2
    exit 1
fi

for i in "${!BUDGET_RATES[@]}"; do
    budget_rate="${BUDGET_RATES[$i]}"
    device_idx=$((i % NUM_DEVICES))
    device="${DEVICES[$device_idx]}"
    log_file="${RESULT_DIR}/eval_budget_${budget_rate}.log"
    LOG_FILES+=("$log_file")

    echo "  [start] budget_rate=${budget_rate} | device=${device}"

    EVAL_CMD=("$PYTHON_BIN" "$EVAL_SCRIPT" --checkpoint "$CHECKPOINT" --blueprint "$BLUEPRINT" --budget_rate "$budget_rate" --device "$device")

    if [ -n "$TARGET_RETURN" ]; then
        EVAL_CMD+=(--target_return "$TARGET_RETURN")
    fi

    if [ -n "$SCALE" ]; then
        EVAL_CMD+=(--scale "$SCALE")
    fi

    if [ -n "$DATA_PATH" ]; then
        EVAL_CMD+=(--data "$DATA_PATH")
    fi

    "${EVAL_CMD[@]}" > "$log_file" 2>&1 &
    PIDS+=($!)
done

echo ""
echo "  Waiting for ${#PIDS[@]} evaluation jobs..."

# ---------- Wait for all jobs ----------
FAILED=0
for i in "${!PIDS[@]}"; do
    pid="${PIDS[$i]}"
    budget_rate="${BUDGET_RATES[$i]}"
    if wait "$pid"; then
        echo "  [done] budget_rate=${budget_rate}"
    else
        echo "  [failed] budget_rate=${budget_rate}, see log: ${LOG_FILES[$i]}"
        FAILED=$((FAILED + 1))
    fi
done

if [ "$FAILED" -gt 0 ]; then
    echo ""
    echo "  Warning: ${FAILED} job(s) failed"
fi

# ---------- Summarise results ----------
echo ""
echo "=================================================================="
echo "  ${EXPERIMENT_NAME} / ${CKPT_NAME} evaluation results"
echo "=================================================================="
printf "  %-16s %-14s %-14s %-16s %-12s\n" "Metric" "Score(β=2)" "Score(β=5)" "AvgConversion" "ExceedRate"
echo "  --------------------------------------------------------------------------"

# Parse results from each log file
COMBINED_SCORE=0
COMBINED_CONVERSION=0
UNPARSED=0
CSV_FILE="${RESULT_DIR}/summary.csv"
echo "Metric,Score_beta2,Score_beta5,AvgConversion,ExceedRate" > "$CSV_FILE"

for i in "${!BUDGET_RATES[@]}"; do
    budget_rate="${BUDGET_RATES[$i]}"
    log_file="${LOG_FILES[$i]}"

    if [ -f "$log_file" ]; then
        # Parse metrics from the AuctionNet eval_logger output format:
        # "Final Results => Score(β=2): 0.0000 | Score(β=5): 0.0000 | Conversion: 0.0000 | Exceed: 0.0000"
        # Python is used rather than `grep -oP`, which is a GNU extension and
        # silently unavailable on BSD/macOS grep.
        metrics=$("$PYTHON_BIN" -c '
import re, sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()


def last(pattern):
    hits = re.findall(pattern, text)
    return hits[-1] if hits else "PARSE_ERROR"


print(last(r"Score\(\u03b2=2\):\s*([\d.]+)"),
      last(r"Score\(\u03b2=5\):\s*([\d.]+)"),
      last(r"Conversion:\s*([\d.]+)"),
      last(r"Exceed:\s*([\d.]+)"))
' "$log_file" 2>/dev/null || echo "PARSE_ERROR PARSE_ERROR PARSE_ERROR PARSE_ERROR")
        read -r score_beta2 score_beta5 avg_conv exceed_rate <<< "$metrics"

        if [[ "$score_beta2 $score_beta5 $avg_conv $exceed_rate" != *PARSE_ERROR* ]]; then
            COMBINED_SCORE=$("$PYTHON_BIN" -c "print($COMBINED_SCORE + $score_beta2)")
        else
            score_beta2="PARSE_ERROR"
            score_beta5="PARSE_ERROR"
            avg_conv="PARSE_ERROR"
            exceed_rate="PARSE_ERROR"
            UNPARSED=$((UNPARSED + 1))
        fi

        if [ "$avg_conv" != "PARSE_ERROR" ] && [ -n "$avg_conv" ]; then
            COMBINED_CONVERSION=$("$PYTHON_BIN" -c "print($COMBINED_CONVERSION + $avg_conv)")
        fi
    else
        score_beta2="PARSE_ERROR"
        score_beta5="PARSE_ERROR"
        avg_conv="PARSE_ERROR"
        exceed_rate="PARSE_ERROR"
        UNPARSED=$((UNPARSED + 1))
    fi

    printf "  %-16s %-14s %-14s %-16s %-12s\n" "score_penalty" "$score_beta2" "$score_beta5" "$avg_conv" "$exceed_rate"
    # Output conversion as a separate row for framework parsing (key: Conversions)
    printf "  %-16s %-14s %-14s %-16s %-12s\n" "Conversions" "$avg_conv" "$score_beta5" "$avg_conv" "$exceed_rate"
    # Output exceed rate as auxiliary info with real value
    printf "  %-16s %-14s %-14s %-16s %-12s\n" "ExceedRate" "$exceed_rate" "$exceed_rate" "$exceed_rate" "$exceed_rate"
    echo "score_penalty,${score_beta2},${score_beta5},${avg_conv},${exceed_rate}" >> "$CSV_FILE"
done

# Do not rank an incomplete evaluation against candidates that ran on all budgets.
if [ "$UNPARSED" -gt 0 ] || [ "$FAILED" -gt 0 ]; then
    echo "  Status: FAILED — ${UNPARSED} missing result(s), ${FAILED} crashed job(s)" >&2
    exit 1
fi

COMBINED_TOTAL=$("$PYTHON_BIN" -c "print($COMBINED_SCORE + $COMBINED_CONVERSION)")

echo "  --------------------------------------------------------------------------"
echo "  Combined Score(β=2): $COMBINED_TOTAL"
echo "  Score(β=2) only: $COMBINED_SCORE"
echo "  Conversion only: $COMBINED_CONVERSION"
echo "  Detailed logs: ${RESULT_DIR}/eval_budget_*.log"
echo "  Summary CSV  : ${CSV_FILE}"
echo "=================================================================="
