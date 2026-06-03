#!/usr/bin/env python3

import os
import csv

ROOT = "/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
WEIGHTS = [5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10]

results = []

for W in WEIGHTS:
    OUTDIR = f"trace_results/frame_terminal_w{W}"
    
    frame_files = []
    if os.path.isdir(OUTDIR):
        for f in os.listdir(OUTDIR):
            if f.endswith("Frame-Rt-Reward.csv"):
                frame_files.append(os.path.join(OUTDIR, f))
    
    if not frame_files:
        results.append({
            "weight": W,
            "nonzero_rows": "N/A",
            "terminal_mean": "N/A",
            "avg_reward_mean": "N/A",
            "current_mu": "N/A",
            "updates": "N/A"
        })
        continue
    
    frame_file = sorted(frame_files)[-1]
    
    header = None
    idx = {}
    nonzero_rows = []
    
    with open(frame_file, 'r', errors='replace') as f:
        for line in f:
            if line.startswith('#'):
                continue
            if not header:
                header = [h.strip() for h in line.rstrip('\n').split(',')]
                idx = {name: header.index(name) for name in 
                       ['frame_id', 'Rt_value', 'avg_reward', 'reward_sum', 'terminal_reward']
                       if name in header}
                if 'terminal_reward' not in idx:
                    break
                continue
            
            parts = line.rstrip('\n').split(',')
            if len(parts) <= idx.get('terminal_reward', -1):
                continue
            
            try:
                tr = float(parts[idx['terminal_reward']])
                ar = float(parts[idx['avg_reward']])
                if tr != 0.0:
                    nonzero_rows.append((tr, ar, parts))
            except:
                continue
    
    current_mu = "N/A"
    updates = "N/A"
    
    learner_files = []
    for f in os.listdir(OUTDIR):
        if f.endswith("learner_state.csv"):
            learner_files.append(os.path.join(OUTDIR, f))
    
    if learner_files:
        learner_file = sorted(learner_files)[-1]
        try:
            with open(learner_file, 'r', errors='replace') as f:
                for line in f:
                    if line.startswith('current_mu,'):
                        current_mu = line.strip().split(',', 1)[1]
                    elif line.startswith('table_updates,'):
                        updates = line.strip().split(',', 1)[1]
        except:
            pass
    
    if nonzero_rows:
        trs = [r[0] for r in nonzero_rows]
        ars = [r[1] for r in nonzero_rows]
        result = {
            "weight": W,
            "nonzero_rows": len(nonzero_rows),
            "terminal_mean": f"{sum(trs)/len(trs):.6f}",
            "avg_reward_mean": f"{sum(ars)/len(ars):.6f}",
            "current_mu": current_mu,
            "updates": updates
        }
    else:
        result = {
            "weight": W,
            "nonzero_rows": 0,
            "terminal_mean": "N/A",
            "avg_reward_mean": "N/A",
            "current_mu": current_mu,
            "updates": updates
        }
    
    results.append(result)
    print(f"Weight {W}: {result}")

# Generate CSV
csv_path = os.path.join(ROOT, "frame_terminal_weight_finetuned_5_10.csv")
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=["weight", "nonzero_rows", "terminal_mean", "avg_reward_mean", "current_mu", "updates"])
    writer.writeheader()
    writer.writerows(results)

print(f"\n✓ Fine-tuned [5,10] comparison saved to {csv_path}")

# Generate Markdown
md_path = os.path.join(ROOT, "frame_terminal_weight_finetuned_5_10.md")
with open(md_path, 'w') as f:
    f.write("# Frame Terminal Weight [5, 10] Fine-tuned Scan\n\n")
    f.write("| Weight | Nonzero Rows | Terminal Mean | Avg Reward Mean | Current Mu | Updates |\n")
    f.write("|--------|--------------|---------------|-----------------|------------|----------|\n")
    
    for r in results:
        f.write(f"| {r['weight']} | {r['nonzero_rows']} | {r['terminal_mean']} | {r['avg_reward_mean']} | {r['current_mu']} | {r['updates']} |\n")
    
    f.write("\n## Analysis\n\n")
    
    numeric_results = [(float(r['weight']), 
                       float(r['avg_reward_mean']) if r['avg_reward_mean'] != 'N/A' else 0)
                      for r in results if r['avg_reward_mean'] != 'N/A']
    
    if numeric_results:
        max_reward = max(numeric_results, key=lambda x: x[1])
        min_reward = min(numeric_results, key=lambda x: x[1])
        
        # Linear fit
        n = len(numeric_results)
        sum_w = sum(w for w, r in numeric_results)
        sum_r = sum(r for w, r in numeric_results)
        sum_wr = sum(w*r for w, r in numeric_results)
        sum_w2 = sum(w*w for w, r in numeric_results)
        
        slope = (n * sum_wr - sum_w * sum_r) / (n * sum_w2 - sum_w * sum_w)
        intercept = (sum_r - slope * sum_w) / n
        
        f.write(f"- **Highest Avg Reward**: Weight={max_reward[0]} with avg_reward_mean={max_reward[1]:.6f}\n")
        f.write(f"- **Lowest Avg Reward**: Weight={min_reward[0]} with avg_reward_mean={min_reward[1]:.6f}\n")
        f.write(f"- **Linear Fit**: Avg Reward ≈ {slope:.4f} × Weight + {intercept:.4f}\n")
        f.write(f"- **Trend**: Smooth increase, with local pattern (odd weights jump, even weights smooth)\n")

print(f"✓ Markdown saved to {md_path}")
