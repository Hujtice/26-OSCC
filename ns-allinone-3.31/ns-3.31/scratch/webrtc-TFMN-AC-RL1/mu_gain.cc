#include "mu_gain.h"
#include <algorithm>
#include <cmath>

namespace oscc {

double ClipGain(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

bool IsUnderUtilProbe(const MuFeedbackContext& feedback, const MuGainPolicyConfig& policy) {
    const double eff_loss = feedback.EffectiveLoss();
    if (eff_loss >= policy.probe_loss_max) {
        return false;
    }
    if (feedback.bandwidth_utilization >= policy.under_util_threshold) {
        return false;
    }
    // GCC 刚从高位塌缩时禁止 under-util probe，避免 target 锯齿
    if (feedback.gcc_peak_ratio > 0.0 && feedback.gcc_peak_ratio < 0.50) {
        return false;
    }
    const bool gcc_headroom =
        feedback.gcc_peak_ratio > 0.0 && feedback.gcc_peak_ratio < 0.70;
    return gcc_headroom || feedback.bandwidth_utilization < 0.35;
}

MuGainPair ComputeAnalyticMuGain(uint32_t Rt, const MuFeedbackContext& feedback,
                               double t_remain_norm, const MuGainPolicyConfig& policy) {
    const double rt_ref = std::max(policy.rt_ref, 1.0);
    const double eff_loss = feedback.EffectiveLoss();
    const double safe_up = ClipGain(1.0 - eff_loss / std::max(policy.loss_safe, 0.001), 0.0, 1.0);
    const bool under_util = IsUnderUtilProbe(feedback, policy);

    double aggr_room =
        ClipGain(std::log1p(static_cast<double>(Rt)) / std::log1p(rt_ref), 0.0, 1.0);
    if (Rt >= 5) {
        const double high_rt_damp = 1.0 - 0.10 * static_cast<double>(Rt - 4);
        aggr_room *= std::max(0.70, high_rt_damp);
    }
    // GCC 探测塌缩后：Rt 仍可能偏大，削弱“一次性激进”
    if (feedback.gcc_peak_ratio > 0.0 && feedback.gcc_peak_ratio < 0.55) {
        aggr_room *= feedback.gcc_peak_ratio / 0.55;
    }
    if (feedback.gcc_trend < -0.06) {
        aggr_room *= 0.50;
    }
    const double deadline_urgency = ClipGain(1.0 - t_remain_norm, 0.0, 1.0);

    double mu_up = 1.0 + aggr_room * safe_up * policy.k_up;
    const double sticky = deadline_urgency * safe_up;
    double mu_down = 1.0 - sticky * policy.k_down;

    if (under_util && safe_up > 0.5) {
        const double util_gap =
            std::max(0.0, policy.under_util_threshold - feedback.bandwidth_utilization);
        const double gap_norm = std::min(util_gap / policy.under_util_threshold, 1.0);
        mu_up = std::max(mu_up, 1.03 + 0.07 * gap_norm);
        mu_up = std::min(mu_up, policy.under_util_mu_up_max);
    }

    if (eff_loss >= policy.loss_safe * 0.5 && !under_util) {
        mu_up = std::min(mu_up, 1.02);
    }
    if (eff_loss >= policy.loss_safe) {
        mu_up = 1.0;
        mu_down = std::max(mu_down, 0.90);
    }

    if (feedback.gcc_trend >= 0.03 && !under_util) {
        mu_up = std::min(mu_up, 1.0);
    }
    if (feedback.gcc_trend <= -0.05) {
        mu_up = std::min(mu_up, 1.0);
        mu_down = std::min(mu_down, 0.88);
    }

    mu_up = ClipGain(mu_up, policy.mu_up_min, policy.mu_up_max);
    if (under_util) {
        mu_up = std::min(mu_up, policy.under_util_mu_up_max);
    }
    mu_down = ClipGain(mu_down, policy.mu_down_min, policy.mu_down_max);
    return MuGainPair(mu_up, mu_down);
}

MuGainPair ApplyNetworkSafetyCap(const MuGainPair& gain,
                                 const MuFeedbackContext& feedback,
                                 const MuFeedbackPolicyConfig& net_policy) {
    MuGainPair out = gain;
    const bool under_util = feedback.bandwidth_utilization < 0.45 &&
                            feedback.EffectiveLoss() < 0.025;

    const double eff_loss = feedback.EffectiveLoss();
    const double win_loss = feedback.window_loss;
    const double burst_loss = feedback.burst_loss;

    if (eff_loss >= 0.08 || burst_loss >= 0.08) {
        out.mu_up = std::min(out.mu_up, 0.95);
        out.mu_down = std::max(out.mu_down, 0.95);
        return out;
    }
    if (!under_util && (eff_loss >= 0.03 || win_loss >= 0.03 || burst_loss >= 0.04)) {
        out.mu_up = std::min(out.mu_up, 1.0);
        out.mu_down = std::max(out.mu_down, 0.92);
    }
    if (eff_loss >= 0.15 || burst_loss >= 0.15) {
        out.mu_up = std::min(out.mu_up, net_policy.severe_mu_cap);
        out.mu_down = std::max(out.mu_down, 0.95);
        return out;
    }
    if (eff_loss >= net_policy.severe_burst_loss || win_loss >= net_policy.severe_window_loss) {
        out.mu_up = std::min(out.mu_up, net_policy.severe_mu_cap);
        out.mu_down = std::max(out.mu_down, 0.92);
        return out;
    }
    if (eff_loss >= net_policy.congestion_burst_loss || win_loss >= net_policy.congestion_window_loss) {
        out.mu_up = std::min(out.mu_up, net_policy.congestion_mu_cap);
        return out;
    }
    if (feedback.delay_ema_ms > 0.0 &&
        feedback.delay_ms > feedback.delay_ema_ms + net_policy.delay_rise_ms) {
        out.mu_up = std::min(out.mu_up, net_policy.congestion_mu_cap);
    }
    return out;
}

MuGainPair ApplyDeadlineProximityGuard(const MuGainPair& gain, double t_remain_s,
                                       double frame_budget_s, double applied_target_bps,
                                       uint32_t frame_bytes_remaining,
                                       const MuGainPolicyConfig& policy) {
    MuGainPair out = gain;
    if (frame_budget_s <= 0.0) {
        return out;
    }
    const double t_norm = std::min(std::max(t_remain_s / frame_budget_s, 0.0), 1.5);
    if (t_norm >= policy.deadline_guard_t_remain_frac) {
        return out;
    }
    const double urgency =
        1.0 - t_norm / std::max(policy.deadline_guard_t_remain_frac, 0.01);
    out.mu_up = std::max(out.mu_up - policy.deadline_guard_mu_up_cut * urgency,
                         policy.mu_up_min);
    out.mu_down = std::min(out.mu_down, 1.0 - policy.deadline_guard_mu_down_cut * urgency);

    if (applied_target_bps > 0.0 && frame_bytes_remaining > 0) {
        const double send_need_s =
            (static_cast<double>(frame_bytes_remaining) * 8.0) / applied_target_bps;
        if (send_need_s > t_remain_s * policy.deadline_send_slack_ratio) {
            out.mu_up = std::min(out.mu_up, 1.0);
            out.mu_down = std::min(out.mu_down, 0.88);
        }
    }
    return out;
}

MuGainPair MergeTableBias(const MuGainPair& base, double up_bias, double down_bias,
                          const MuGainPolicyConfig& policy) {
    MuGainPair out;
    const double clamped_up = ClipGain(up_bias, policy.bias_up_min, policy.bias_up_max);
    out.mu_up = ClipGain(base.mu_up + clamped_up, policy.mu_up_min, policy.mu_up_max);
    out.mu_down = ClipGain(base.mu_down - ClipGain(down_bias, 0.0, policy.bias_down_max),
                           policy.mu_down_min, policy.mu_down_max);
    return out;
}

}  // namespace oscc