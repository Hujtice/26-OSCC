#!/usr/bin/env bash
# Run convergence diagnostics: hold-out eval + single-trace repeat training.
set -euo pipefail

NS3_ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
chmod +x "${NS3_ROOT}/Online_Training_results/run_holdout_eval.sh"
chmod +x "${NS3_ROOT}/Online_Training_results/run_single_trace_repeat.sh"

echo "========== [1/2] Hold-out eval =========="
bash "${NS3_ROOT}/Online_Training_results/run_holdout_eval.sh"

echo ""
echo "========== [2/2] Single-trace repeat (AItrans_3 x5) =========="
bash "${NS3_ROOT}/Online_Training_results/run_single_trace_repeat.sh"

echo ""
echo "All diagnostics finished. See GOLD_Training_results/diagnostics/"
