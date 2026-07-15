#ifndef COMMON_TYPES_H
#define COMMON_TYPES_H

#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>
#include <sys/time.h>
#include "ns3/core-module.h"

namespace oscc {

// ============================================================================
// 常量定义
// ============================================================================
const uint32_t DEFAULT_PACKET_SIZE = 1500;
const uint32_t kBwUnit = 1000000;
const uint64_t kMillisPerSecond = 1000;
const uint64_t kMicroPerMillis = 1000;

// ============================================================================
// 工具函数
// ============================================================================
inline uint64_t get_os_millis() {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (uint64_t)(tv.tv_sec * 1000 + tv.tv_usec / 1000);
}

// ============================================================================
// 包级别的状态记录
// ============================================================================
struct PacketStateRecord {
    uint32_t frame_id;
    uint32_t packet_index;
    double mu_used;
    uint32_t Rt;
    double loss_rate;
    double reward;
    ns3::Time send_time;
    ns3::Time recivied_time;
    ns3::Time deadline;
    double bandwidth_utilization;
    double p_delay_value;
    double p_loss_value;
    double p_mddl_value;
    double current_delay;
    
    PacketStateRecord() : frame_id(0), packet_index(0), mu_used(1.0), 
                         Rt(0), loss_rate(0.0), reward(0.0),
                         bandwidth_utilization(0.0), p_delay_value(0.0),
                         p_loss_value(0.0), p_mddl_value(0.0), current_delay(0.0) {}
};

// ============================================================================
// Rt分组奖励记录结构
// ============================================================================
struct RtGroupRewardRecord {
    uint32_t frame_id;
    uint32_t Rt_value;
    double loss_rate;
    double mu_used;
    double avg_reward;
    uint32_t packet_count;
    ns3::Time start_time;
    ns3::Time end_time;
    double reward_sum;
    double terminal_reward;
    
    RtGroupRewardRecord() : frame_id(0), Rt_value(0), loss_rate(0.0), 
                           mu_used(1.0), avg_reward(0.0), packet_count(0), 
                           start_time(ns3::Seconds(0)), end_time(ns3::Seconds(0)),
                           reward_sum(0.0), terminal_reward(0.0) {}
    
    RtGroupRewardRecord(uint32_t fid, uint32_t rt, double loss, double mu, 
                       double reward, uint32_t count, ns3::Time start, ns3::Time end,
                       double sum, double terminal)
        : frame_id(fid), Rt_value(rt), loss_rate(loss), mu_used(mu),
          avg_reward(reward), packet_count(count), 
          start_time(start), end_time(end), reward_sum(sum), terminal_reward(terminal) {}
};

// ============================================================================
// Trace数据结构，包含四列数据
// ============================================================================
struct TraceData {
    ns3::Time timestamp;
    double bandwidth;
    double rtt;
    double loss;
    
    TraceData() : timestamp(ns3::Seconds(0)), bandwidth(0.0), rtt(0.0), loss(0.0) {}
    
    TraceData(ns3::Time ts, double bw, double rt, double l) 
        : timestamp(ts), bandwidth(bw), rtt(rt), loss(l) {}
};

// ============================================================================
// MuLearner 相关数据结构
// ============================================================================

// 状态结构：Rt + 网络反馈 + 视频 urgency（Route A 扩展，供查表/RL 共用）
struct MuState {
    double rt = 0.0;
    double loss = 0.01;           // 窗口 loss
    double burst_loss = 0.01;
    double delay_ema_ms = 0.0;
    double gcc_trend = 0.0;
    double t_remain_norm = 1.0;   // T_remain / max(Rt*RTT, RTT)，越小越紧迫
    double mu_prev = 1.0;

    MuState() = default;
    MuState(double r, double l) : rt(r), loss(l) {}

    double EffectiveLoss() const {
        return std::max(loss, burst_loss);
    }
};

// GCC 调速非对称增益：涨速 ×μ_up，跌速 ×μ_down（μ_down<1 表示少跟跌）
struct MuGainPair {
    double mu_up = 1.0;
    double mu_down = 1.0;

    MuGainPair() = default;
    MuGainPair(double up, double down) : mu_up(up), mu_down(down) {}

    double EffectiveMu() const {
        return 0.5 * (mu_up + mu_down);
    }
};

// Route B 增益策略（解析式 + 表偏置）
struct MuGainPolicyConfig {
    double rt_ref = 4.0;
    double loss_safe = 0.04;
    double k_up = 0.15;
    double k_down = 0.18;
    double mu_up_min = 1.0;
    double mu_up_max = 1.08;
    double mu_down_min = 0.82;
    double mu_down_max = 1.0;
    double gcc_bw_floor_bps = 100000.0;
    // target 相对 gcc 的上限（防 overshoot）
    double target_up_cap_ratio = 1.06;
    // 单次上调不超过当前 target 的比例
    double max_rise_ratio_per_step = 0.08;
    double max_fall_ratio_per_step = 0.06;
    double max_rise_bps_per_step = 300000.0;
    double target_hold_floor_bps = 200000.0;
    // 仿真中相对 trace 容量的上限倍数（0=不启用）
    double trace_cap_ratio = 1.05;
    // under-util 主动 probe（loss 低且远低于链路容量时）
    double under_util_threshold = 0.45;
    double probe_loss_max = 0.025;
    double under_util_cap_ratio = 1.10;
    double under_util_max_rise_ratio = 0.12;
    double under_util_probe_gap_frac = 0.15;
    double under_util_mu_up_max = 1.10;
    double bias_up_min = -0.12;
    double bias_up_max = 0.18;
    double bias_down_max = 0.20;
    double gain_slew_max = 0.03;
    double gain_apply_interval_ms = 80.0;
    // 打破 Rt-μ-GCC 正反馈：GCC 塌缩后冷却、target 平滑、Rt 带宽/跌落限速
    double gcc_collapse_cooldown_ms = 3000.0;
    double target_ema_alpha = 0.40;
    double rt_slew_drop_frac = 0.30;
    double rt_bw_applied_blend = 0.70;
    // 临近 deadline：抑制 μ_up，避免高位发不完帧
    double deadline_guard_t_remain_frac = 0.40;
    double deadline_guard_mu_up_cut = 0.08;
    double deadline_guard_mu_down_cut = 0.10;
    double deadline_send_slack_ratio = 0.95;
};

// 动作结构：μ_up/μ_down（mu 字段兼容日志为 EffectiveMu）
struct MuAction {
    double mu;
    double mu_down;
    double log_prob;

    MuAction() : mu(1.0), mu_down(1.0), log_prob(0.0) {}
    MuAction(double up, double lp = 0.0)
        : mu(up), mu_down(1.0), log_prob(lp) {}
    MuAction(double up, double down, double lp)
        : mu(up), mu_down(down), log_prob(lp) {}
    explicit MuAction(const MuGainPair& g, double lp = 0.0)
        : mu(g.mu_up), mu_down(g.mu_down), log_prob(lp) {}
};

// 经验结构：用于组级更新
struct MuExperience {
    MuState state;
    MuAction action;
    double reward;
    uint32_t frame_id;
    uint32_t rt_value;
    
    MuExperience() : reward(0.0), frame_id(0), rt_value(0) {}
    MuExperience(const MuState& s, const MuAction& a, double r, uint32_t fid, uint32_t rt)
        : state(s), action(a), reward(r), frame_id(fid), rt_value(rt) {}
};

// μ 反馈控制上下文（仅依赖 GCC/RTCP 可观测信号，不依赖 trace 容量）
struct MuFeedbackContext {
    double window_loss = 0.01;
    double burst_loss = 0.01;
    double delay_ms = 0.0;
    double delay_ema_ms = 0.0;
    double gcc_bw_bps = 0.0;
    // (recent_gcc - older_gcc) / older_gcc；负值表示 GCC 估计在下降
    double gcc_trend = 0.0;
    // 接收速率 / 链路容量（EMA）；与 gcc 估计耦合，不能单独判断 under-util
    double bandwidth_utilization = 1.0;
    // 当前 GCC / 近窗 GCC 峰值；<1 表示估计远低于近期可达水平（可 probe）
    double gcc_peak_ratio = 1.0;

    double EffectiveLoss() const {
        return std::max(window_loss, burst_loss);
    }
};

// μ 反馈策略参数（可部署，不依赖 link trace）
struct MuFeedbackPolicyConfig {
    double probe_boost_max = 1.05;
    double probe_window_loss_max = 0.015;
    double probe_burst_loss_max = 0.03;
    double congestion_window_loss = 0.025;
    double congestion_burst_loss = 0.04;
    double severe_window_loss = 0.08;
    double severe_burst_loss = 0.10;
    double severe_mu_cap = 0.88;
    double congestion_mu_cap = 0.93;
    double delay_rise_ms = 15.0;
    double delay_spike_ratio = 1.5;
    double gcc_drop_ratio = -0.05;
    // GCC 已在快速上升时不再叠加 μ>1，避免放大 overshoot
    double gcc_rise_cap_for_probe = 0.03;
    double recovery_window_loss_max = 0.03;
    double recovery_burst_loss_max = 0.04;
    double recovery_mu_floor = 1.03;
    // U 低于此阈值且 loss 低、GCC 在升 → 允许 probe 抬 μ
    double under_util_threshold = 0.6;
    double mu_slew_max_up = 0.03;
    double mu_slew_max_down = 0.03;
};

// 查表学习器：单个 (Rt, loss) 格子 — 存 μ_up/μ_down 偏置（非固定 μ）
struct MuTableEntry {
    double mu_up_bias = 0.0;
    double mu_down_bias = 0.0;
    double baseline_reward = 0.0;
    double last_reward = 0.0;
    uint32_t visit_count = 0;

    MuTableEntry() = default;
    explicit MuTableEntry(double up_bias, double down_bias = 0.0)
        : mu_up_bias(up_bias), mu_down_bias(down_bias) {}
};

// 学习器配置结构
struct MuLearnerConfig {
    double mu_min = 0.5;
    double mu_max = 1.5;
    double rt_max = 20.0;
    double loss_max = 0.1;
    double learning_rate = 0.01;
    double learning_rate_min = 0.0001;
    double learning_rate_decay = 1.0;  // multiply per Bandit update; 1.0 = constant
    double mu_step_max = 0.01;  // 单次调整 μ 的上限（相对当前 μ 的 ± 步长）
    double baseline_decay = 0.95;
    double grad_clip = 1.0;
    double advantage_clip = 0.0;  // 0 = disabled
    double exploration_sigma = 0.05;
    double exploration_sigma_min = 0.0;
    double exploration_decay = 1.0;  // multiply per Bandit update; 1.0 = constant
    bool exploration_enabled = true;
    double reward_clip_max = 0.0;  // 0 = disabled; clip reward before baseline/advantage
    bool episode_smooth_reward = false;  // use running episode mean as reward signal
    bool advantage_normalize = false;    // divide advantage by running reward std
    double reward_var_decay = 0.999;   // EMA decay for reward mean/variance tracking
    double advantage_norm_eps = 1e-4;
    double initial_mu = 1.0;
    double loss_bin_size = 0.01;
    std::string table_model_path = "";
    std::string bandit_model_path = "";  // 空则默认 <model_dir>/<instance>_bandit_theta.csv
    bool table_persistent = true;
    bool table_enforce_monotonic = true;
    bool table_update_enabled = false;  // true: 根据 reward 在线更新表；false: 仅查表
    std::vector<double> initial_theta = {0.0, 0.0, 0.0};
    // <0: seed from std::random_device (non-reproducible); >=0: fixed RNG seed
    int64_t rng_seed = -1;
    
    MuLearnerConfig() {}
};

// ============================================================================
// 强化学习状态数据结构
// ============================================================================
struct RLState {
    double mu;
    double reward;
    double bandwidth_utilization;
    double p_delay;
    double p_loss;
    double p_mddl;
    double current_delay;
    double current_loss_rate;
    double miss_deadline_time;
    uint32_t transmission_opportunities;
    ns3::Time packet_send_time;
    ns3::Time frame_deadline;
    
    RLState() : mu(1.0), reward(0.0), bandwidth_utilization(0.0), 
                p_delay(0.0), p_loss(0.0), p_mddl(0.0),
                current_delay(0.0), current_loss_rate(0.0), 
                miss_deadline_time(0.0), transmission_opportunities(0) {}
};

} // namespace oscc

#endif // COMMON_TYPES_H