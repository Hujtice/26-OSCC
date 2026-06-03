#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
cd "$ROOT"

TRACE="traces/traces/AItrans/AItrans_2.log"
WEIGHTS=(5 5.5 6 6.5 7 7.5 8 8.5 9 9.5 10)

for W in "${WEIGHTS[@]}"; do
  OUTDIR="trace_results/frame_terminal_w${W}"
  INST="ftw${W}"
  MODEL="/tmp/aitrans_mu_model_w${W}.csv"
  LOG="/home/hjt/trace_run_w${W}.txt"
  mkdir -p "$OUTDIR"
  echo "=== RUN weight=${W} ==="
  ./waf --run "scratch/webrtc-TFMN-AC-RL1/webrtc-TFMN-AC-RL1 --learner=true --learner_type=table --mu_table_model=${MODEL} --trace=${TRACE} --folder=${OUTDIR} --it=${INST} --skip=true --frame_terminal_weight=${W}" > "$LOG" 2>&1

  FILE=$(ls -1 "$OUTDIR"/*Frame-Rt-Reward.csv | tail -n1)
  LSTATE=$(ls -1 "$OUTDIR"/*learner_state.csv | tail -n1)
  python3 - "$FILE" "$LSTATE" "$W" <<'PY'
import sys,csv,math
file=sys.argv[1]
learner=sys.argv[2]
weight=sys.argv[3]
# Find header line
header=None
with open(file,'r',errors='replace') as f:
    for line in f:
        if line.startswith('#'):
            continue
        header=[h.strip() for h in line.rstrip('\n').split(',')]
        if 'terminal_reward' in header:
            break
if not header:
    print(f'weight={weight} ERROR no header')
    sys.exit(1)
idx={name:header.index(name) for name in ['frame_id','Rt_value','avg_reward','reward_sum','terminal_reward'] if name in header}
rows=[]
with open(file,'r',errors='replace') as f:
    for line in f:
        if line.startswith('#') or line.startswith('frame_id,'):
            continue
        parts=line.rstrip('\n').split(',')
        if len(parts)<=idx['terminal_reward']:
            continue
        try:
            tr=float(parts[idx['terminal_reward']])
            ar=float(parts[idx['avg_reward']])
        except:
            continue
        if tr != 0.0:
            rows.append((tr,ar,parts))

# learner state parse
current_mu='NA'
updates='NA'
if learner:
    try:
        with open(learner,'r',errors='replace') as f:
            for line in f:
                if line.startswith('current_mu,'):
                    current_mu=line.strip().split(',',1)[1]
                elif line.startswith('table_updates,'):
                    updates=line.strip().split(',',1)[1]
    except FileNotFoundError:
        pass

if rows:
    trs=[r[0] for r in rows]
    ars=[r[1] for r in rows]
    print(f'weight={weight} nonzero_rows={len(rows)} terminal_mean={sum(trs)/len(trs):.6f} terminal_min={min(trs):.6f} terminal_max={max(trs):.6f} avg_reward_mean={sum(ars)/len(ars):.6f} current_mu={current_mu} updates={updates}')
    # Print one representative line: closest to median terminal reward
    s=sorted(rows, key=lambda x:x[0])
    mid=s[len(s)//2]
    print('sample_median_like:', f'frame_id={mid[2][idx["frame_id"]]}', f'Rt_value={mid[2][idx["Rt_value"]]}', f'avg_reward={mid[2][idx["avg_reward"]]}', f'reward_sum={mid[2][idx["reward_sum"]]}', f'terminal_reward={mid[2][idx["terminal_reward"]]}')
else:
    print(f'weight={weight} nonzero_rows=0 current_mu={current_mu} updates={updates}')
PY
  echo "--- tail log weight=${W} ---"
  tail -n 5 "$LOG" || true
  echo
 done
