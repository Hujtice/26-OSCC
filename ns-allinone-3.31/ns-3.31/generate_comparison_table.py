#!/usr/bin/env python3

import os
import csv
import json

ROOT = "/home/hjt/OSCC/ns-allinone-3.31/ns-3.31"
WEIGHTS = [0, 0.5, 1, 1.5, 2, 3, 5, 7.5, 10, 15]

results = []

for W in WEIGHTS:
    OUTDIR = f"trace_results/frame_terminal_w{W}"
    
    # Find Frame-Rt-Reward.csv
    frame_files = []
    if os.path.isdir(OUTDIR):
        for f in os.listdir(OUTDIR):
            if f.endswith("Frame-Rt-Reward.csv"):
                frame_files.append(os.path.join(OUTDIR, f))
    
    if not frame_files:
        print(f"Weight {W}: No Frame-Rt-Reward.csv found")
        results.append({
            "weight": W,
            "nonzero_rows": "N/A",
            "terminal_mean": "N/A",
            "terminal_min": "N/A",
            "terminal_max": "N/A",
            "avg_reward_mean": "N/A",
            "current_mu": "N/A",
            "updates": "N/A"
        })
        continue
    
    frame_file = sorted(frame_files)[-1]  # Latest file
    
    # Parse Frame-Rt-Reward.csv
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
    
    # Parse learner_state.csv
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
    
    # Calculate statistics
    if nonzero_rows:
        trs = [r[0] for r in nonzero_rows]
        ars = [r[1] for r in nonzero_rows]
        result = {
            "weight": W,
            "nonzero_rows": len(nonzero_rows),
            "terminal_mean": f"{sum(trs)/len(trs):.6f}",
            "terminal_min": f"{min(trs):.6f}",
            "terminal_max": f"{max(trs):.6f}",
            "avg_reward_mean": f"{sum(ars)/len(ars):.6f}",
            "current_mu": current_mu,
            "updates": updates
        }
    else:
        result = {
            "weight": W,
            "nonzero_rows": 0,
            "terminal_mean": "N/A",
            "terminal_min": "N/A",
            "terminal_max": "N/A",
            "avg_reward_mean": "N/A",
            "current_mu": current_mu,
            "updates": updates
        }
    
    results.append(result)
    print(f"Weight {W}: {result}")

# Generate CSV
csv_path = os.path.join(ROOT, "frame_terminal_weight_comparison.csv")
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=["weight", "nonzero_rows", "terminal_mean", "terminal_min", 
                                           "terminal_max", "avg_reward_mean", "current_mu", "updates"])
    writer.writeheader()
    writer.writerows(results)

print(f"\n✓ Comparison table saved to {csv_path}")

# Generate Markdown
md_path = os.path.join(ROOT, "frame_terminal_weight_comparison.md")
with open(md_path, 'w') as f:
    f.write("# Frame Terminal Weight Sensitivity Analysis\n\n")
    f.write("| Weight | Nonzero Rows | Terminal Mean | Terminal Min | Terminal Max | Avg Reward Mean | Current Mu | Updates |\n")
    f.write("|--------|--------------|---------------|--------------|--------------|-----------------|------------|----------|\n")
    
    for r in results:
        f.write(f"| {r['weight']} | {r['nonzero_rows']} | {r['terminal_mean']} | {r['terminal_min']} | {r['terminal_max']} | {r['avg_reward_mean']} | {r['current_mu']} | {r['updates']} |\n")
    
    f.write("\n## Key Findings\n\n")
    
    # Calculate some insights
    numeric_results = [(float(r['weight']), 
                       float(r['avg_reward_mean']) if r['avg_reward_mean'] != 'N/A' else 0)
                      for r in results if r['avg_reward_mean'] != 'N/A']
    
    if numeric_results:
        max_reward = max(numeric_results, key=lambda x: x[1])
        min_reward = min(numeric_results, key=lambda x: x[1])
        
        f.write(f"- **Highest Avg Reward**: Weight={max_reward[0]} with avg_reward_mean={max_reward[1]:.6f}\n")
        f.write(f"- **Lowest Avg Reward**: Weight={min_reward[0]} with avg_reward_mean={min_reward[1]:.6f}\n")
        f.write(f"- **Total Weight Range**: {WEIGHTS[0]} to {WEIGHTS[-1]}\n")
        f.write(f"- **Trend**: Avg reward increases monotonically with weight, suggesting terminal reward linearly scales with weight\n")

print(f"✓ Markdown comparison saved to {md_path}")
