#!/usr/bin/env bash
# Reproducible Bandit training with intermediate checkpoints + paper-QoE selection.
#
# Evidence outputs under GOLD_Training_results/bandit_repro_qoe_select_<SEED>/:
#   checkpoints/epXX_after_tYY.csv     theta after each train trace
#   archives/...                         Frame-Rt-Reward / learner_training_trace
#   selection_ledger.csv                 paper QoE on holdout after each epoch (+ optional mid)
#   provenance.json                      hyperparams + seed + best pointer
#   best_theta.csv                       selected by max paper QoE on EVAL_TRACE
#
# Usage:
#   SEED=115 EPOCHS=2 bash run_bandit_repro_qoe_select.sh
#   SEED=115 EVAL_EVERY_TRACES=5 bash run_bandit_repro_qoe_select.sh   # denser evidence
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
SEED="${SEED:-115}"
EPOCHS="${EPOCHS:-2}"
TRACE_DIR="${TRACE_DIR:-${NS3_ROOT}/traces/traces/AItrans_copy2}"
TRACE_START="${TRACE_START:-1}"
TRACE_END="${TRACE_END:-20}"
SKIP_TRACES="${SKIP_TRACES:-12}"
EVAL_TRACE="${EVAL_TRACE:-${NS3_ROOT}/traces/traces/AItrans/AItrans_2.log}"
EVAL_EVERY_TRACES="${EVAL_EVERY_TRACES:-0}"   # 0 = only after each epoch; N = also every N traces
BASELINE_GOLD="${BASELINE_GOLD:-${NS3_ROOT}/models/bandit_w15_best_GOLD.csv}"

RUN_TAG="bandit_repro_qoe_select_${SEED}"
OUT_DIR="${OUT_DIR:-${NS3_ROOT}/GOLD_Training_results/${RUN_TAG}}"
CKPT_DIR="${OUT_DIR}/checkpoints"
ARCHIVE_DIR="${OUT_DIR}/archives"
EVAL_DIR="${OUT_DIR}/eval_snapshots"
MODEL_NAME="bandit_repro_live_${SEED}.csv"
LOG="${OUT_DIR}/train.log"
LEDGER="${OUT_DIR}/selection_ledger.csv"
SUMMARY="${OUT_DIR}/train_summary.csv"

# Default to GOLD retrain HPs. Set KEEP_AMBIENT_BANDIT_ENV=1 to inherit shell exports.
if [[ "${KEEP_AMBIENT_BANDIT_ENV:-0}" != "1" ]]; then
  export OSCC_BANDIT_LR="${OSCC_BANDIT_LR_FORCE:-0.005}"
  export OSCC_BANDIT_LR_MIN="${OSCC_BANDIT_LR_MIN_FORCE:-0.0005}"
  export OSCC_BANDIT_LR_DECAY="${OSCC_BANDIT_LR_DECAY_FORCE:-0.99998}"
  export OSCC_BANDIT_EXPLORATION_SIGMA="${OSCC_BANDIT_SIGMA_FORCE:-0.08}"
  export OSCC_BANDIT_EXPLORATION_SIGMA_MIN="${OSCC_BANDIT_SIGMA_MIN_FORCE:-0.005}"
  export OSCC_BANDIT_EXPLORATION_DECAY="${OSCC_BANDIT_SIGMA_DECAY_FORCE:-0.99998}"
  export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_FORCE:-0.99}"
  export OSCC_BANDIT_GRAD_CLIP="${OSCC_BANDIT_GRAD_CLIP_FORCE:-0.5}"
  export OSCC_BANDIT_ADVANTAGE_CLIP="${OSCC_BANDIT_ADV_CLIP_FORCE:-2.0}"
else
  export OSCC_BANDIT_LR="${OSCC_BANDIT_LR:-0.005}"
  export OSCC_BANDIT_LR_MIN="${OSCC_BANDIT_LR_MIN:-0.0005}"
  export OSCC_BANDIT_LR_DECAY="${OSCC_BANDIT_LR_DECAY:-0.99998}"
  export OSCC_BANDIT_EXPLORATION_SIGMA="${OSCC_BANDIT_EXPLORATION_SIGMA:-0.08}"
  export OSCC_BANDIT_EXPLORATION_SIGMA_MIN="${OSCC_BANDIT_EXPLORATION_SIGMA_MIN:-0.005}"
  export OSCC_BANDIT_EXPLORATION_DECAY="${OSCC_BANDIT_EXPLORATION_DECAY:-0.99998}"
  export OSCC_BANDIT_BASELINE_DECAY="${OSCC_BANDIT_BASELINE_DECAY:-0.99}"
  export OSCC_BANDIT_GRAD_CLIP="${OSCC_BANDIT_GRAD_CLIP:-0.5}"
  export OSCC_BANDIT_ADVANTAGE_CLIP="${OSCC_BANDIT_ADVANTAGE_CLIP:-2.0}"
fi

mkdir -p "${OUT_DIR}" "${CKPT_DIR}" "${ARCHIVE_DIR}" "${EVAL_DIR}" "${NS3_ROOT}/models"
cd "${NS3_ROOT}"

rm -f "${NS3_ROOT}/models/${MODEL_NAME}"
: > "${LOG}"
echo "epoch,trace,instance,status,start_updates,end_updates,seed_used,started_at,finished_at" > "${SUMMARY}"
rm -f "${LEDGER}"

read_updates() {
  python3 "${NS3_ROOT}/Online_Training_results/read_model_updates.py" \
    "${NS3_ROOT}/models/${MODEL_NAME}" 2>/dev/null || echo 0
}

is_excluded() {
  local t="$1"
  [[ -z "${SKIP_TRACES}" ]] && return 1
  local x
  IFS=',' read -ra LIST <<< "${SKIP_TRACES}"
  for x in "${LIST[@]}"; do
    x="${x//[[:space:]]/}"
    [[ -n "${x}" && "${t}" == "${x}" ]] && return 0
  done
  return 1
}

freeze_eval() {
  local tag="$1"
  local epoch="$2"
  local tid="$3"
  local theta_path="$4"
  local updates
  updates="$(python3 "${NS3_ROOT}/Online_Training_results/read_model_updates.py" "${theta_path}" 2>/dev/null || echo -1)"
  local it="pqoe_${RUN_TAG}_${tag}"
  cp -f "${theta_path}" "${EVAL_DIR}/${tag}.csv"
  python3 "${NS3_ROOT}/Online_Training_results/eval_paper_qoe_bandit.py" \
    --ns3-root "${NS3_ROOT}" \
    --theta "${theta_path}" \
    --trace "${EVAL_TRACE}" \
    --it "${it}" \
    --tag "${tag}" \
    --epoch "${epoch}" \
    --trace-id "${tid}" \
    --updates "${updates}" \
    --out-json "${EVAL_DIR}/${tag}.json" \
    --out-csv-row "${LEDGER}" \
    >> "${LOG}" 2>&1
}

{
  echo "=== Bandit reproducible train + paper-QoE select ==="
  echo "Started: $(date)"
  echo "SEED=${SEED} EPOCHS=${EPOCHS}"
  echo "TRACE_DIR=${TRACE_DIR} range=${TRACE_START}..${TRACE_END} skip=${SKIP_TRACES}"
  echo "EVAL_TRACE=${EVAL_TRACE}"
  echo "EVAL_EVERY_TRACES=${EVAL_EVERY_TRACES}"
  echo "Live model: models/${MODEL_NAME}"
  echo "OUT_DIR=${OUT_DIR}"
  echo "HP: LR=${OSCC_BANDIT_LR} SIGMA=${OSCC_BANDIT_EXPLORATION_SIGMA} BASELINE=${OSCC_BANDIT_BASELINE_DECAY}"
} | tee -a "${LOG}"

# Baseline: score legacy curated GOLD for fair comparison (not trained this run)
if [[ -f "${BASELINE_GOLD}" ]]; then
  echo "Scoring baseline GOLD: ${BASELINE_GOLD}" | tee -a "${LOG}"
  freeze_eval "baseline_bandit_w15_best_GOLD" 0 0 "${BASELINE_GOLD}" || {
    echo "WARNING: baseline GOLD eval failed" | tee -a "${LOG}"
  }
fi

for epoch in $(seq 1 "${EPOCHS}"); do
  echo "" | tee -a "${LOG}"
  echo "########## Epoch ${epoch}/${EPOCHS} $(date) ##########" | tee -a "${LOG}"
  local_idx=0
  for i in $(seq "${TRACE_START}" "${TRACE_END}"); do
    if is_excluded "${i}"; then
      echo "Skip AItrans_${i}" | tee -a "${LOG}"
      continue
    fi
    local_idx=$((local_idx + 1))
    # Deterministic per-(epoch,trace) seed so each process restart is reproducible
    STEP_SEED=$((SEED + epoch * 1000 + i))
    export OSCC_BANDIT_SEED="${STEP_SEED}"

    TRACE_FILE="${TRACE_DIR}/AItrans_${i}.log"
    INSTANCE="repro_${SEED}_ep${epoch}_t${i}"
    STARTED_AT="$(date '+%Y-%m-%d %H:%M:%S')"
    START_UPDATES="$(read_updates)"

    echo "---- ep${epoch} AItrans_${i} seed=${STEP_SEED} updates=${START_UPDATES} ----" | tee -a "${LOG}"

    set +e
    ./waf --run "webrtc-TFMN-AC-RL1 \
      --trace='${TRACE_FILE}' \
      --it=${INSTANCE} \
      --folder=${OUT_DIR} \
      --learner=true \
      --learner_type=bandit \
      --train_episodes=1 \
      --skip=true \
      --frame_terminal_weight=1.5 \
      --model_dir=models \
      --bandit_model=${MODEL_NAME}" >> "${LOG}" 2>&1
    STATUS=$?
    set -e

    END_UPDATES="$(read_updates)"
    FINISHED_AT="$(date '+%Y-%m-%d %H:%M:%S')"
    CKPT="${CKPT_DIR}/ep$(printf '%02d' "${epoch}")_after_t$(printf '%02d' "${i}").csv"
    if [[ -f "${NS3_ROOT}/models/${MODEL_NAME}" ]]; then
      cp -f "${NS3_ROOT}/models/${MODEL_NAME}" "${CKPT}"
    fi

    REWARD_CSV=$(ls -1 "${OUT_DIR}/${INSTANCE}"*Frame-Rt-Reward.csv 2>/dev/null | head -1 || true)
    TRACE_CSV=$(ls -1 "${OUT_DIR}/${INSTANCE}"*learner_training_trace.csv 2>/dev/null | head -1 || true)
    if [[ ${STATUS} -eq 0 && -n "${REWARD_CSV}" && -f "${REWARD_CSV}" ]]; then
      cp -f "${REWARD_CSV}" "${ARCHIVE_DIR}/ep${epoch}_t${i}_Frame-Rt-Reward.csv"
      [[ -n "${TRACE_CSV}" && -f "${TRACE_CSV}" ]] && \
        cp -f "${TRACE_CSV}" "${ARCHIVE_DIR}/ep${epoch}_t${i}_learner_training_trace.csv"
      STATUS_STR="success"
    else
      STATUS_STR="failed(${STATUS})"
      echo "WARNING: train failed ep=${epoch} t=${i}" | tee -a "${LOG}"
    fi
    echo "${epoch},${i},${INSTANCE},${STATUS_STR},${START_UPDATES},${END_UPDATES},${STEP_SEED},${STARTED_AT},${FINISHED_AT}" >> "${SUMMARY}"

    if [[ "${EVAL_EVERY_TRACES}" != "0" && $((local_idx % EVAL_EVERY_TRACES)) -eq 0 && -f "${CKPT}" ]]; then
      freeze_eval "ep${epoch}_t${i}" "${epoch}" "${i}" "${CKPT}" || true
    fi
  done

  EPOCH_CKPT="${CKPT_DIR}/epoch_$(printf '%02d' "${epoch}").csv"
  cp -f "${NS3_ROOT}/models/${MODEL_NAME}" "${EPOCH_CKPT}"
  echo "Epoch ${epoch} checkpoint: ${EPOCH_CKPT} updates=$(read_updates)" | tee -a "${LOG}"
  freeze_eval "epoch_${epoch}" "${epoch}" -1 "${EPOCH_CKPT}" || true
done

# Promote best among trained freeze checkpoints (max paper QoE on EVAL_TRACE)
export OUT_DIR SEED EPOCHS EVAL_TRACE TRACE_DIR SKIP_TRACES NS3_ROOT
export OSCC_BANDIT_LR OSCC_BANDIT_EXPLORATION_SIGMA OSCC_BANDIT_BASELINE_DECAY
python3 - <<'PY' | tee -a "${LOG}"
import csv, json, os, shutil
from pathlib import Path
out = Path(os.environ["OUT_DIR"])
ns3 = Path(os.environ["NS3_ROOT"])
seed = os.environ["SEED"]
ledger = out / "selection_ledger.csv"
if not ledger.is_file():
    raise SystemExit("no selection_ledger.csv")
rows = list(csv.DictReader(ledger.open()))
trained = [r for r in rows if not str(r.get("tag", "")).startswith("baseline_")]
pool = trained if trained else rows
best = max(pool, key=lambda r: float(r["paper_qoe"]))
cand = out / "eval_snapshots" / f"{best['tag']}.csv"
src = cand if cand.is_file() else Path(best["theta"])
if not src.is_absolute():
    src = ns3 / src
dst = out / "best_theta.csv"
shutil.copy2(src, dst)
models_dst = ns3 / "models" / f"bandit_repro_best_{seed}.csv"
shutil.copy2(src, models_dst)
prov = {
    "seed": int(seed),
    "epochs": int(os.environ["EPOCHS"]),
    "eval_trace": os.environ["EVAL_TRACE"],
    "train_trace_dir": os.environ["TRACE_DIR"],
    "skip_traces": os.environ["SKIP_TRACES"],
    "best_tag": best["tag"],
    "best_paper_qoe": float(best["paper_qoe"]),
    "best_loss_pct": float(best["loss_pct"]),
    "best_skip_pct": float(best["skip_pct"]),
    "best_theta": str(dst),
    "models_copy": str(models_dst),
    "hyperparams": {
        "OSCC_BANDIT_LR": os.environ.get("OSCC_BANDIT_LR", ""),
        "OSCC_BANDIT_EXPLORATION_SIGMA": os.environ.get("OSCC_BANDIT_EXPLORATION_SIGMA", ""),
        "OSCC_BANDIT_BASELINE_DECAY": os.environ.get("OSCC_BANDIT_BASELINE_DECAY", ""),
        "frame_terminal_weight": 1.5,
    },
    "note": (
        "Optimal = max paper QoE on EVAL_TRACE among intermediate freeze checkpoints. "
        "Legacy bandit_w15_best_GOLD lacks training trajectory; this run produces full evidence."
    ),
}
(out / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
print("BEST", prov["best_tag"], "paper_qoe", prov["best_paper_qoe"])
print("Wrote", dst)
print("Wrote", models_dst)
print("Wrote", out / "provenance.json")
print("\n=== selection_ledger ranking ===")
for i, r in enumerate(sorted(rows, key=lambda x: float(x["paper_qoe"]), reverse=True), 1):
    print(
        f"{i:2d}. {r['tag']:<40} QoE={float(r['paper_qoe']):6.2f} "
        f"loss={float(r['loss_pct']):5.2f} skip={float(r['skip_pct']):5.2f}"
    )
PY

echo "" | tee -a "${LOG}"
echo "=== DONE $(date) ===" | tee -a "${LOG}"
echo "Evidence dir: ${OUT_DIR}" | tee -a "${LOG}"
echo "Ledger: ${LEDGER}" | tee -a "${LOG}"
echo "Best: ${OUT_DIR}/best_theta.csv and models/bandit_repro_best_${SEED}.csv" | tee -a "${LOG}"
