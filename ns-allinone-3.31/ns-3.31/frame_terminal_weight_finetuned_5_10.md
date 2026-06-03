# Frame Terminal Weight [5, 10] Fine-tuned Scan

| Weight | Nonzero Rows | Terminal Mean | Avg Reward Mean | Current Mu | Updates |
|--------|--------------|---------------|-----------------|------------|----------|
| 5 | 7911 | 0.875299 | 7.700495 | 1.1 | 10659 |
| 5.5 | 8063 | 0.837741 | 4.846122 | 1.09 | 10508 |
| 6 | 8063 | 0.837741 | 5.264992 | 1.09 | 10508 |
| 6.5 | 8063 | 0.837741 | 5.683863 | 1.09 | 10508 |
| 7 | 8063 | 0.837741 | 6.102734 | 1.09 | 10508 |
| 7.5 | 7911 | 0.875299 | 9.888742 | 1.1 | 10659 |
| 8 | 8063 | 0.837741 | 6.940475 | 1.09 | 10508 |
| 8.5 | 8063 | 0.837741 | 7.359346 | 1.09 | 10508 |
| 9 | 8063 | 0.837741 | 7.778216 | 1.09 | 10508 |
| 9.5 | 8063 | 0.837741 | 8.197087 | 1.09 | 10508 |
| 10 | 7911 | 0.875299 | 12.076988 | 1.1 | 10659 |

## Analysis

- **Highest Avg Reward**: Weight=10.0 with avg_reward_mean=12.076988
- **Lowest Avg Reward**: Weight=5.5 with avg_reward_mean=4.846122
- **Linear Fit**: Avg Reward ≈ 0.8548 × Weight + 1.0288
- **Trend**: Smooth increase, with local pattern (odd weights jump, even weights smooth)
