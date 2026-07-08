#!/usr/bin/env bash
# Demonstrate Rt–mu relationship: high/stable Rt -> higher and convergent mu.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
cd "${NS3_ROOT}"

TRACE_DIR="${NS3_ROOT}/traces/traces/AItrans/AItrans_7.log"
OUT_DIR="${NS3_ROOT}/Rt_demo_results"
MODEL="bandit_w15_best_GOLD.csv"
mkdir -p "${OUT_DIR}"

run_case() {
  local trace_name="$1"
  local instance="$2"
  local trace_file="${TRACE_DIR}/${trace_name}"
  echo "=== Running ${instance} on ${trace_name} ==="
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace=${trace_file} \
    --it=${instance} \
    --folder=Rt_demo_results \
    --eval_only=true \
    --learner_type=bandit \
    --skip=true \
    --frame_terminal_weight=1.5 \
    --model_dir=models \
    --bandit_model=${MODEL} \
    --train_episodes=1"
}

# Case A: stepped bandwidth (low Rt -> high Rt)
run_case "Rt_demo_step_bw.log" "RtMuDemo_step"

# Case B: flat high bandwidth (stable high Rt)
run_case "Rt_demo_flat_high.log" "RtMuDemo_flat"

for tag in step flat; do
  csv=$(ls "${OUT_DIR}"/RtMuDemo_${tag}*Frame-Rt-Reward.csv 2>/dev/null | head -1)
  if [[ -n "${csv}" ]]; then
    python3 "${NS3_ROOT}/Online_Training_results/plot_rt_mu_relationship.py" \
      "${csv}" \
      --model "${NS3_ROOT}/models/${MODEL}" \
      --title "Rt–μ demo (${tag})" \
      --out "${OUT_DIR}/rt_mu_${tag}.png"
  fi
done

echo "Done. See ${OUT_DIR}/rt_mu_*.png"
