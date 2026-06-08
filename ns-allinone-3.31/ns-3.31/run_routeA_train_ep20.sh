#!/usr/bin/env bash
set -euo pipefail

cd /home/hjt/OSCC/ns-allinone-3.31/ns-3.31

LOG=routeA_train_ep20_console.log
PIDFILE=routeA_train_ep20.pid
TOTAL=20

echo "=== Route A: ${TOTAL} episodes (separate runs, shared mu table) ===" | tee "$LOG"
echo "Started at $(date)" | tee -a "$LOG"
echo "PID=$$" > "$PIDFILE"

for ep in $(seq 1 "$TOTAL"); do
  echo "" | tee -a "$LOG"
  echo "========== Episode ${ep}/${TOTAL} started at $(date) ==========" | tee -a "$LOG"
  ./waf --run "webrtc-TFMN-AC-RL1 \
    --trace=traces/traces/AItrans/AItrans_2.log \
    --it=routeA_train_ep${ep} \
    --folder=trace_results \
    --table_lookup=true \
    --learner=true \
    --train_episodes=1 \
    --group_loss_penalty=0.5 \
    --loss_window_s=0.5 \
    --burst_loss_window_s=0.15 \
    --skip=true \
    --mu_table_model=/tmp/routeA_test_mu_table.csv" \
    >> "$LOG" 2>&1
  echo "========== Episode ${ep}/${TOTAL} finished at $(date) ==========" | tee -a "$LOG"
done

echo "=== All ${TOTAL} episodes completed at $(date) ===" | tee -a "$LOG"
rm -f "$PIDFILE"
