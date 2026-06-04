#ifndef MU_GAIN_H
#define MU_GAIN_H

#include "common_types.h"

namespace oscc {

// 解析式：Rt 大→更敢加速；Rt 小且 loss 低→更粘性少减速；loss 高→压制 μ_up
MuGainPair ComputeAnalyticMuGain(uint32_t Rt, const MuFeedbackContext& feedback,
                               double t_remain_norm, const MuGainPolicyConfig& policy);

// 网络安全 cap：只限制 μ_up、必要时抬高 μ_down（跟跌）
MuGainPair ApplyNetworkSafetyCap(const MuGainPair& gain,
                                 const MuFeedbackContext& feedback,
                                 const MuFeedbackPolicyConfig& net_policy);

// 合并表偏置 + 限幅
MuGainPair MergeTableBias(const MuGainPair& base, double up_bias, double down_bias,
                          const MuGainPolicyConfig& policy);

double ClipGain(double v, double lo, double hi);

bool IsUnderUtilProbe(const MuFeedbackContext& feedback, const MuGainPolicyConfig& policy);

// 临近 playout deadline 时抑制激进提速，避免高位突发导致收不完→跳帧→miss deadline
MuGainPair ApplyDeadlineProximityGuard(const MuGainPair& gain, double t_remain_s,
                                       double frame_budget_s, double applied_target_bps,
                                       uint32_t frame_bytes_remaining,
                                       const MuGainPolicyConfig& policy);

}  // namespace oscc

#endif  // MU_GAIN_H
