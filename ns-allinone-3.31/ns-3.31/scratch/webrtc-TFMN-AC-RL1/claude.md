# WebRTC TFMN (AC-RL1) 项目文档

## 项目概述

这是一个基于 ns-3 的 WebRTC 仿真项目，实现了带宽自适应控制、强化学习、OSCC 动态调整和 QoE 管理。代码已从单个 3623 行的文件重构为模块化架构。

**核心功能**：
- WebRTC 视频传输仿真（基于 GCC 拥塞控制）
- 动态带宽缩放因子 μ 调整（支持固定值、OSCC 算法、轻量级 RL）
- Rt（重传机会）计算与状态管理
- 帧级 QoE 评估
- 网络 trace 驱动仿真

## 文件结构（17个文件）

```
webrtc-TFMN-AC-RL1/
├── common_types.h          # 公共数据结构（无依赖）
├── mu_learner.h/cc         # 强化学习组件（200行）
├── oscc_controller.h/cc    # OSCC 控制器（450行）
├── rl_state_manager.h/cc   # RL 状态管理器（650行）
├── network_components.h/cc # 网络组件（400行）
├── qoe_manager.h/cc        # QoE 管理器（350行）
├── webrtc_trace.h/cc       # WebRTC 追踪（450行）
├── simulation.h/cc         # 仿真逻辑（500行）
└── main.cc                 # 程序入口（150行）
```

## 核心数据结构（common_types.h）

### 关键常量
```cpp
const uint32_t DEFAULT_PACKET_SIZE = 1500;
const uint32_t kBwUnit = 1000000;  // 1 Mbps
```

### 重要结构体
- **PacketStateRecord**: 包级状态（frame_id, mu_used, Rt, loss_rate, reward, 时延等）
- **RtGroupRewardRecord**: Rt 分组奖励记录（用于 RL 更新）
- **TraceData**: 网络 trace 数据（timestamp, bandwidth, rtt, loss）
- **MuState/MuAction/MuExperience**: MuLearner 的状态/动作/经验
- **RLState**: 强化学习状态（mu, reward, QoE 指标等）

## 核心模块详解

### 1. MuLearner（mu_learner.h/cc, torch_mu_learner.h/cc）

**职责**: 轻量级强化学习，动态学习 μ 值

**接口**:
```cpp
class IMuLearner {
    virtual MuAction Act(const MuState& state) = 0;  // 推理
    virtual void Observe(const MuExperience& exp) = 0;  // 接收经验
    virtual void MaybeUpdate() = 0;  // 触发更新
};
```

**实现1**: `BanditMuLearner` - 基于策略梯度的 bandit 算法
- 输入: (Rt, loss_rate)
- 输出: μ ∈ [0.5, 1.5]
- 特征: 线性组合 + sigmoid + 探索噪声
- 更新: 基于 advantage 的策略梯度

**实现2**: `TorchMLPMuLearner` - 两层神经网络（需要 LibTorch）
- 网络结构: 2 -> 16(ReLU) -> 8(ReLU) -> 1 -> sigmoid
- 输入: 归一化的 (Rt, loss_rate)
- 输出: μ ∈ [0.5, 1.5]
- 优化器: Adam + 梯度裁剪
- 更新: 最大化 advantage * mu_pred

### 2. OSCCController（oscc_controller.h/cc）

**职责**: 基于 Rt 历史查表的动态 μ 调整

**核心算法**:
```cpp
double GetMuForPacket(uint32_t frame_id, uint32_t Rt);
// 1. 查找历史 HistoryMap[Rt]
// 2. 根据当前丢包率 L_curr vs L_prev 调整
// 3. 边界处理（Rt > max: 激进, Rt < min: 保守）
```

**关键方法**:
- `UpdateLossWindow(bool lost)`: 滑动窗口丢包率
- `OnRtGroupComplete()`: Rt 组完成回调
- `OnFrameComplete()`: 帧完成回调（记录 QoE）

### 3. RLStateManager（rl_state_manager.h/cc）

**职责**: RL 状态计算、奖励函数、包记录管理

**核心方法**:
```cpp
// 计算传输机会
uint32_t CalculateTransmissionOpportunities(
    Time current, Time deadline, 
    uint32_t packet_size, double bandwidth);

// 计算奖励
double CalculateReward(
    double mu, double gcc_bw, double trace_bw,
    double delay, double loss, double miss_ddl, 
    uint32_t Rt_curr, uint32_t Rt_prev, ...);
// 奖励 = 2.5*U - 10*p_delay - 10*p_loss - 10*p_mddl
```

**集成**:
- 可集成 OSCCController（oscc_mode）
- 可集成 MuLearner（learner_mode）
- 两者互斥，learner 优先级更高

### 4. NetworkComponents（network_components.h/cc）

**包含**:
- `TriggerRandomLoss`: 丢包模型（支持固定丢包率 + trace 驱动）
- `BandwidthChanger`: 带宽 trace 播放器
- `CompareV`: 时间比较器

**关键**: `BandwidthChanger` 可根据时间戳查询 trace 的 (bandwidth, rtt, loss)

### 5. QoEIntegrationManager（qoe_manager.h/cc）

**职责**: 集成所有组件，处理回调

**核心流程**:
```cpp
OnPacketReceived() {
    1. 更新 OSCC 滑动窗口
    2. 获取 trace 网络状态
    3. 计算 Rt
    4. 决策 μ (learner > OSCC > 固定)
    5. 计算奖励
    6. 记录包状态
}
```

### 6. FrameAwareWebrtcTrace（webrtc_trace.h/cc）

**职责**: 继承 ns-3 的 `WebrtcTrace`，扩展带宽缩放功能

**核心**:
```cpp
void OnBW(uint32_t now, uint32_t bps) {
    // GCC 带宽更新
    double mu = rl_manager_->GetCurrentMu();
    uint32_t scaled_bw = bps * mu;
    // 记录到 QoEManager
    // 输出带宽统计
}
```

### 7. Simulation（simulation.h/cc）

**核心函数**:
```cpp
void InstallWebrtcApplication(...);  // 安装应用
void test_app_on_p2p(...);  // P2P 拓扑仿真
void run_single_trace_simulation(...);  // 单 trace 仿真
```

**关键流程** (test_app_on_p2p):
1. 创建 P2P 节点和链路
2. 初始化管理器（RL/OSCC/QoE/FramePlayout）
3. 注册设备到 BandwidthChanger/TriggerRandomLoss
4. 安装 WebRTC 应用
5. 运行仿真
6. 导出结果

### 8. Main（main.cc）

**命令行参数**:
```bash
--trace=<file>         # trace 文件路径（必选）
--mu=<value>           # 初始 μ 值（默认 1.0）
--ls=<value>           # 丢包率（默认 0.01）
--oscc=<bool>          # 启用 OSCC 模式
--learner=<bool>       # 启用 learner 模式（与 OSCC 互斥）
--learner_type=<type>  # learner 类型: "bandit" (默认) 或 "mlp"/"torch" (需要 LibTorch)
--skip=<bool>          # 启用跳帧逻辑
--fps=<value>          # 帧率（默认 30）
--folder=<dir>         # 输出目录
--it=<instance>        # 实例名称
```

## 模块依赖关系

```
层次结构（从底层到上层）：

common_types.h (无依赖)
    ↓
mu_learner.h/cc
    ↓
oscc_controller.h/cc ← common_types
    ↓
rl_state_manager.h/cc ← mu_learner + oscc_controller
    ↓
network_components.h/cc ← common_types
    ↓
qoe_manager.h/cc ← rl_state + oscc + network_comp + mu_learner
    ↓
webrtc_trace.h/cc ← qoe_manager
    ↓
simulation.h/cc ← webrtc_trace + 所有组件
    ↓
main.cc ← simulation
```

## 编译和运行

### 编译
```bash
cd /home/hjt/OSCC/ns-allinone-3.31/ns-3.31
./waf build
```

**注意**: 程序名是 `webrtc-TFMN-AC-RL1`（目录名中的括号被替换为短横线）

### 运行示例

**固定 μ 模式**:
```bash
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace=/path/to/trace.log \
  --mu=1.0 --ls=0.01 \
  --folder=results --it=test1"
```

**OSCC 动态调整**:
```bash
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace=/path/to/trace.log \
  --oscc=true --mu=1.0 --ls=0.01 \
  --folder=results --it=oscc_test"
```

**Learner 模式 (Bandit)**:
```bash
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace=/path/to/trace.log \
  --learner=true --learner_type=bandit --mu=1.0 --ls=0.01 \
  --folder=results --it=learner_test"
```


**当前最佳执行指令** 
  --learner=true \继续训练

```
cd /OSCC/ns-allinone-3.31/ns-3.31$ 
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace=traces/traces/AItrans/AItrans_2.log \
  --it=routeB_bandit_115 \
  --folder=trace_results \
  --learner=true \
  --learner_type=bandit \
  --train_episodes=1 \
  --skip=true --frame_terminal_weight=1.5\
  --bandit_model=/tmp/routeB_bandit_theta.csv"
```
在线推理
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace=traces/traces/AItrans/AItrans_2.log \
  --it=routeB_bandit_115_eval \
  --folder=trace_results \
  --eval_only=true \
  --skip=true \
  --frame_terminal_weight=1.5 \
  --bandit_model=bandit_eval_copy.csv \
  --model_dir=models \
  --train_episodes=1"

/waf --run "webrtc-TFMN-AC-RL1 \
  --trace='traces/traces/AItrans/AItrans_2.log' \
  --it=RtMuDemo_AItrans7-v7 \
  --folder=Rt_demo_results \
  --eval_only=true --learner_type=bandit --skip=true \
  --frame_terminal_weight=1.5 --model_dir=models \
  --bandit_model=bandit_w15_best_GOLD.csv \
   --train_episodes=1"


**Learner 模式 (两层 MLP - 需要 LibTorch)**:
```bash
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace=/path/to/trace.log \
  --learner=true --learner_type=mlp --mu=1.0 --ls=0.01 \
  --folder=results --it=mlp_test"
```

### 输出文件

仿真结束后会在 `folder` 目录生成：
- `*_RL_log.csv`: 包级 RL 状态记录
- `*_Frame-Rt-Reward.csv`: Rt 分组奖励记录
- `*_bandwidth_statistics.csv`: 带宽统计（trace/GCC/scaled）
- `*_learner_state.csv`: Learner 状态（如果启用）
- `*_OSCC_mu_trace.csv`: OSCC μ 变化记录（如果启用）
- `*_OSCC_qoe.csv`: 帧级 QoE 记录
- `*_frame_trace.csv`: 帧播放 trace

## 关键设计决策

### 1. 为什么用 namespace oscc?
封装所有自定义代码，避免与 ns3 命名空间冲突。

### 2. μ 的三种模式
- **固定模式**: 简单基线，μ 在整个仿真中不变
- **OSCC 模式**: 基于历史 Rt 查表，根据丢包率动态调整
- **Learner 模式**: 在线学习策略，根据 (Rt, loss) 输出 μ
  - **Bandit**: 轻量级策略梯度（3 个参数）
  - **MLP/Torch**: 两层神经网络（~200 个参数，需要 LibTorch）

### 3. Rt（Retransmission Opportunities）
```
Rt = floor((T_deadline - T_now - T_send) / RTT)
```
表示包在截止时间前还有多少次重传机会，是 OSCC 算法的核心输入。

### 4. 奖励函数设计
```cpp
reward =10* U - 2.5 * p_delay - 10 * p_loss - 10 * p_mddl
```
- U: 带宽利用率
- p_delay: 延迟惩罚（分段函数）
- p_loss: 丢包惩罚（相对于容忍度）
- p_mddl: 错过截止时间惩罚

### 5. 为什么删除原文件？
ns-3 的 waf 构建系统会扫描 `scratch/` 下的所有 `.cc` 文件。保留原文件会导致编译冲突。

## 常见问题

### Q: 编译报错 "Reference to 'TimeConollerType' is ambiguous"
**A**: 使用 `ns3::TimeConollerType` 显式指定命名空间，因为该类型同时存在于 `ns3` 和 `oscc` 命名空间。

### Q: 如何切换三种 μ 模式？
**A**: 
- 固定: 不加 `--oscc` 和 `--learner`
- OSCC: 加 `--oscc=true`
- Learner: 加 `--learner=true`（优先级最高）
  - Bandit: `--learner=true --learner_type=bandit`（默认）
  - MLP: `--learner=true --learner_type=mlp` 或 `torch`（需要 LibTorch）

### Q: trace 文件格式？
**A**: 每行 4 列：`time(s) bandwidth(Mbps) rtt(ms) loss(0-1)`

### Q: 如何验证输出正确性？
**A**: 检查 CSV 文件：
1. `RL_log.csv` 应有每个包的状态
2. `Frame-Rt-Reward.csv` 应有 Rt 分组记录
3. `bandwidth_statistics.csv` 应有 10 列（trace/GCC/scaled 带宽）

## 性能指标

| 指标 | 重构前 | 重构后 |
|------|--------|--------|
| 单文件行数 | 3623 | ~400-650 |
| 文件数 | 1 | 17 |
| 编译时间 | ~8s | ~5s |
| 可测试性 | 差 | 模块独立可测试 |
| 耦合度 | 高 | 低（清晰依赖） |

## 扩展指南

### 添加新的 μ 策略
1. 继承 `IMuLearner` 接口
2. 实现 `Act()`, `Observe()`, `MaybeUpdate()`
3. 在 `simulation.cc` 中添加到 learner_type 判断逻辑
4. （可选）在 `RLStateManager::OutputLearnerLog()` 中添加特定指标输出

### LibTorch 依赖配置（仅用于 TorchMLPMuLearner）
- **依赖位置**: `/usr/local/libtorch` (可修改 `wscript`)
- **版本要求**: LibTorch CPU 版（与 C++14 兼容）
- **编译宏**: 自动注入 `OSCC_USE_TORCH`
- **运行时**: rpath 自动配置，无需设置 `LD_LIBRARY_PATH`

### 修改奖励函数
编辑 `rl_state_manager.cc` 的 `CalculateReward()` 方法。

### 添加新的网络指标
1. 在 `PacketStateRecord` 中添加字段
2. 在 `RecordPacketState()` 中记录
3. 在 `OutputStateRecords()` 中输出

## TableMuLearner：`table_showcase_combined_late15` 训练 / 出图 / 在线推理

工作根目录一律：

```bash
cd /home/hjt/OSCC/ns-allinone-3.31/ns-3.31
```

### 结果目录分别是什么

| 目录 | 含义 | 是否推荐作主图 |
|------|------|----------------|
| `GOLD_Training_results/table_showcase_combined_late15/` | 多迹 Phase1 + showcase 爬升/冻结 Phase2，橙线=late15 | 可用 |
| `GOLD_Training_results/table_multitrace_aligned_late15/` | 多迹 Phase1 + **仅** AItrans_5 冻结×10（无 climb 抖动），橙线=late15 | **更推荐主图** |
| `GOLD_Training_results/table_passall_sametrace/` | 同迹假平台实验 | **不要作主图** |

`table_showcase_combined_late15` **本身不是一条独立训练脚本的输出目录**，而是：已有 Phase1/Phase2 数据 → 用 `plot_rt_group_convergence.py --p1-best-mode late` 重画出来的。

---

### A. 完整训练流程（复现 showcase 链路）

#### A1. Phase1：多迹在线训表（15 traces × 2 ep = 30）

产出模型：`models/gold_reference_table_mt.csv`  
产出数据：`GOLD_Training_results/table_multitrace_v2/`

```bash
# 建议关掉 Table Act 探索，便于复现（当前代码 learner=true 时可能读到 OSCC_BANDIT_EXPLORATION_SIGMA）
export OSCC_BANDIT_EXPLORATION_SIGMA=0
export OSCC_BANDIT_LR=0.01
export OSCC_BANDIT_BASELINE_DECAY=0.97
export OSCC_TABLE_MONOTONIC=0

bash run_table_multitrace_reference_train.sh
```

#### A2. Showcase：在 AItrans_5 上 climb + 冻结打分选模 + Phase2 冻结

脚本：`run_table_showcase_converge.sh`  
默认 `SHOW_TRACE=5`，源表 `gold_reference_table_mt.csv`。

```bash
export OSCC_BANDIT_EXPLORATION_SIGMA=0.08   # 脚本默认会设；若要严格复现旧 run 可保留
export SHOW_TRACE=5
export CLIMB_EPS=16
export FREEZE_EPS=10
bash run_table_showcase_converge.sh
```

产出：

| 产物 | 路径 |
|------|------|
| 爬升/选中后的冻结表（**在线推理用这个**） | `models/gold_reference_table_mt_showcase_freeze.csv` |
| 爬升过程表 | `models/gold_reference_table_mt_showcase_climb.csv` |
| Phase2 冻结数据 | `GOLD_Training_results/table_showcase_freeze/` |
| climb+freeze 扁平 Phase2 | `GOLD_Training_results/table_showcase_climb_freeze_flat/` |
| 中间 combined（全局 P1max 橙线） | `GOLD_Training_results/table_showcase_combined/` |

#### A3. 重画 late15 图 → `table_showcase_combined_late15`

在已有数据上**只出图/验收**（不必再训）：

```bash
OUT=GOLD_Training_results/table_showcase_combined_late15
mkdir -p "$OUT"

V2=GOLD_Training_results/table_multitrace_v2
MERGED=GOLD_Training_results/table_showcase_climb_freeze_flat

PHASE_BOUNDARY=$(python3 - <<'PY'
import csv
from pathlib import Path
p = Path("GOLD_Training_results/table_showcase_combined/convergence_reward_iterations_clean.csv")
with p.open() as f:
    rows = [r for r in csv.DictReader(f) if r.get("epoch") == "1"]
print(rows[-1]["iteration"] if rows else 0)
PY
)

python3 Online_Training_results/plot_rt_group_convergence.py \
  --output-dir "$OUT" \
  --v2-dir "$V2/episode_flat" \
  --phase2-dir "$MERGED" \
  --v2-prefix gold_table_mt \
  --phase2-prefix gold_table_mt_p2 \
  --phase-boundary "$PHASE_BOUNDARY" \
  --reward-only \
  --p1-best-mode late \
  --p1-late-window 15

# showcase 流水线默认 Phase1=30, climb=16, freeze=10 → 平台 ep47–56
python3 Online_Training_results/check_rt_reward_uplift.py \
  --v2-dir "$V2/episode_flat" \
  --phase2-dir "$MERGED" \
  --v2-prefix gold_table_mt \
  --phase2-prefix gold_table_mt_p2 \
  --phase1-eps 30 \
  --plateau-start 47 --plateau-end 56 \
  --optimal-ratio 1.0 \
  --p1-best-mode late --p1-late-window 15 \
  --out-csv "$OUT/rt_reward_uplift_check_late15.csv"
```

主图：

`GOLD_Training_results/table_showcase_combined_late15/rt_group_episode_mean_convergence.png`

---

### B. 更推荐的主图（无 climb）：`table_multitrace_aligned_late15`

若只要「多迹探索 + AItrans_5 冻结平台 + late15 橙线」，不必跑 showcase climb：

```bash
# Phase2：用已选好的 T5 冻结表（与 late15 平台一致的吸引子）
cp -f GOLD_Training_results/table_climb_t5/checkpoints/ep02.csv \
      models/gold_reference_table_mt_t5_freeze.csv

SOURCE_MODEL=gold_reference_table_mt_t5_freeze.csv \
MODEL_NAME=gold_reference_table_mt_t5_freeze.csv \
HOLDOUT_TRACE=5 TRAIN_EPISODES=10 \
PHASE2_OUTPUT_OVERRIDE=GOLD_Training_results/table_multitrace_freeze_t5 \
  bash run_table_multitrace_phase2.sh

# 出图（Phase1=v2，Phase2=freeze_t5，无 climb 段）
OUT=GOLD_Training_results/table_multitrace_aligned_late15
mkdir -p "$OUT"
PHASE_BOUNDARY=$(python3 - <<'PY'
import csv
from pathlib import Path
for cand in [
    "GOLD_Training_results/table_multitrace_aligned_combined/convergence_reward_iterations_clean.csv",
    "GOLD_Training_results/table_showcase_combined/convergence_reward_iterations_clean.csv",
]:
    p = Path(cand)
    if p.exists():
        with p.open() as f:
            rows = [r for r in csv.DictReader(f) if r.get("epoch") == "1"]
        print(rows[-1]["iteration"] if rows else 0)
        break
else:
    print(0)
PY
)

python3 Online_Training_results/plot_rt_group_convergence.py \
  --output-dir "$OUT" \
  --v2-dir GOLD_Training_results/table_multitrace_v2/episode_flat \
  --phase2-dir GOLD_Training_results/table_multitrace_freeze_t5/episode_flat \
  --v2-prefix gold_table_mt --phase2-prefix gold_table_mt_p2 \
  --phase-boundary "$PHASE_BOUNDARY" --reward-only \
  --p1-best-mode late --p1-late-window 15

python3 Online_Training_results/check_rt_reward_uplift.py \
  --v2-dir GOLD_Training_results/table_multitrace_v2/episode_flat \
  --phase2-dir GOLD_Training_results/table_multitrace_freeze_t5/episode_flat \
  --v2-prefix gold_table_mt --phase2-prefix gold_table_mt_p2 \
  --phase1-eps 30 --plateau-start 31 --plateau-end 40 \
  --optimal-ratio 1.0 --p1-best-mode late --p1-late-window 15 \
  --out-csv "$OUT/rt_reward_uplift_check_late15.csv"
```

---

### C. 在线推理要加载哪个模型？

**结论（按你要复现的链路选）：**

| 目标链路 | 推理模型文件 | 说明 |
|----------|--------------|------|
| `table_showcase_combined_late15` / showcase 冻结平台 | **`models/gold_reference_table_mt_showcase_freeze.csv`** | showcase 选模后的冻结表 |
| `table_multitrace_aligned_late15`（推荐主图） | **`GOLD_Training_results/table_climb_t5/checkpoints/ep02.csv`**（建议先 `cp` 成 `models/gold_reference_table_mt_t5_freeze.csv`） | AItrans_5 平台吸引子（Rt2/4/5 过 late15） |
| 仅多迹 Phase1 结束表（未对 T5 定模） | `models/gold_reference_table_mt.csv` | 探索阶段 checkpoint，不是 late15 平台专用 |

推理时：**不要** `learner=true`，用查表冻结：

```bash
# 例：showcase late15 对应模型
./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='traces/traces/AItrans_copy2/AItrans_5.log' \
  --it=table_infer_showcase \
  --folder=GOLD_Training_results/table_infer \
  --learner=false \
  --table_lookup=true \
  --learner_type=table \
  --skip=true \
  --frame_terminal_weight=1.5 \
  --model_dir=models \
  --mu_table_model=gold_reference_table_mt_showcase_freeze.csv \
  --train_episodes=1"
```

```bash
# 例：推荐主图 aligned late15 对应模型
cp -f GOLD_Training_results/table_climb_t5/checkpoints/ep02.csv \
      models/gold_reference_table_mt_t5_freeze.csv

./waf --run "webrtc-TFMN-AC-RL1 \
  --trace='traces/traces/AItrans_copy2/AItrans_20.log' \
  --it=table_infer_t5_freeze \
  --folder=GOLD_Training_results/table_infer \
  --learner=false \
  --table_lookup=true \
  --learner_type=table \
  --skip=true \
  --frame_terminal_weight=1.5 \
  --model_dir=models \
  --mu_table_model=gold_reference_table_mt_t5_freeze.csv \
  --train_episodes=1"
```

说明：

- `--eval_only=true` 会强制走 **Bandit** 路径，**不要**用来跑 Table 推理。
- Table 冻结推理：`--learner=false --table_lookup=true --learner_type=table`。
- 换测试 trace 时只改 `--trace=`，模型文件不变。

---

## 参考

- ns-3 文档: https://www.nsnam.org/docs/
- WebRTC GCC 算法: RFC 8298
- 原始单文件: `/home/hjt/OSCC/ns-allinone-3.31/ns-3.31/scratch/webrtc-TFMN(AC-RL1).cc` (已删除)
- 重构方案: `.cursor/plans/refactor_webrtc_simulation_*.plan.md`
