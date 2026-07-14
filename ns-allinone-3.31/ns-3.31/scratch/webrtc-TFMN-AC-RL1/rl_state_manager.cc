#include "rl_state_manager.h"
#include "ns3/log.h"
#include "ns3/simulator.h"
#include <algorithm>
#include <iomanip>

#ifdef OSCC_USE_TORCH
#include "torch_mu_learner.h"
#endif

namespace oscc {

NS_LOG_COMPONENT_DEFINE("RLStateManager");

namespace {
constexpr double kMuApplyMinDelta = 0.01;
constexpr double kMuApplySafetyLoss = 0.08;
constexpr double kMuClampMin = 0.85;
constexpr double kMuClampMax = 1.1;

double ClipMuOutput(double mu) {
    return std::max(kMuClampMin, std::min(kMuClampMax, mu));
}
}  // namespace

RLStateManager::RLStateManager() 
    : current_mu_(1.0), current_gain_(1.0, 1.0), last_applied_gain_(1.0, 1.0),
      gain_shaping_enabled_(true), max_loss_rate_(0.05), 
      current_loss_rate_(0.01), last_packet_Rt_(1), current_rtt_(MilliSeconds(30)),
    current_delay_(20.0), oscc_controller_(nullptr), oscc_enabled_(false),
    mu_learner_(nullptr), learner_enabled_(false), learner_update_enabled_(false),
    frame_terminal_weight_(1.0), group_loss_penalty_weight_(0.5), last_feedback_mu_(1.0), last_t_remain_norm_(1.0) {
    std::cout << "=== RLStateManager Constructor ===" << std::endl;
    std::cout << "Default values:" << std::endl;
    std::cout << "  current_mu: " << current_mu_ << std::endl;
    std::cout << "  max_loss_rate: " << max_loss_rate_ << std::endl;
    std::cout << "  current_loss_rate: " << current_loss_rate_ << std::endl;
    std::cout << "==================================" << std::endl;
    NS_LOG_INFO("RLStateManager initialized with default mu=1.0, Lmax=0.05");
}

void RLStateManager::SetParameters(double initial_mu, double lmax, Time rtt) {
    std::cout << "=== RLStateManager::SetParameters ===" << std::endl;
    std::cout << "Received parameters:" << std::endl;
    std::cout << "  initial_mu: " << initial_mu << std::endl;
    std::cout << "  lmax: " << lmax << " (THIS IS THE LOSS RATE PARAMETER)" << std::endl;
    std::cout << "  rtt: " << rtt.GetMilliSeconds() << "ms" << std::endl;
    
    current_mu_ = initial_mu;
    max_loss_rate_ = lmax;
    current_rtt_ = rtt;
    
    std::cout << "After setting:" << std::endl;
    std::cout << "  current_mu: " << current_mu_ << std::endl;
    std::cout << "  max_loss_rate: " << max_loss_rate_ << std::endl;
    std::cout << "  current_loss_rate: " << current_loss_rate_ << " (NOT CHANGED)" << std::endl;
    std::cout << "=====================================" << std::endl;
    NS_LOG_INFO("RLStateManager parameters set: mu=" << current_mu_ 
               << ", Lmax=" << max_loss_rate_ << ", RTT=" << rtt.GetMilliSeconds() << "ms");
}

void RLStateManager::SetMuFeedbackPolicy(const MuFeedbackPolicyConfig& config) {
    mu_feedback_policy_ = config;
    mu_feedback_policy_.probe_boost_max =
        std::max(1.0, std::min(kMuClampMax, mu_feedback_policy_.probe_boost_max));
    std::cout << "=== RLStateManager Feedback Policy (deployable, no trace) ===" << std::endl;
    std::cout << "  probe_boost_max: " << mu_feedback_policy_.probe_boost_max << std::endl;
    std::cout << "  probe_window_loss_max: " << mu_feedback_policy_.probe_window_loss_max << std::endl;
    std::cout << "  probe_burst_loss_max: " << mu_feedback_policy_.probe_burst_loss_max << std::endl;
    std::cout << "  congestion_window_loss: " << mu_feedback_policy_.congestion_window_loss << std::endl;
    std::cout << "  congestion_burst_loss: " << mu_feedback_policy_.congestion_burst_loss << std::endl;
    std::cout << "  severe_window_loss: " << mu_feedback_policy_.severe_window_loss << std::endl;
    std::cout << "  severe_burst_loss: " << mu_feedback_policy_.severe_burst_loss << std::endl;
    std::cout << "  severe_mu_cap: " << mu_feedback_policy_.severe_mu_cap << std::endl;
    std::cout << "  congestion_mu_cap: " << mu_feedback_policy_.congestion_mu_cap << std::endl;
    std::cout << "  delay_rise_ms: " << mu_feedback_policy_.delay_rise_ms << std::endl;
    std::cout << "  gcc_drop_ratio: " << mu_feedback_policy_.gcc_drop_ratio << std::endl;
    std::cout << "  gcc_rise_cap_for_probe: " << mu_feedback_policy_.gcc_rise_cap_for_probe << std::endl;
    std::cout << "  recovery_mu_floor: " << mu_feedback_policy_.recovery_mu_floor << std::endl;
    std::cout << "  under_util_threshold: " << mu_feedback_policy_.under_util_threshold << std::endl;
    std::cout << "  mu_slew up/down: " << mu_feedback_policy_.mu_slew_max_up << "/"
              << mu_feedback_policy_.mu_slew_max_down << std::endl;
    std::cout << "=============================================================" << std::endl;
}

void RLStateManager::SetMuGainPolicy(const MuGainPolicyConfig& config) {
    mu_gain_policy_ = config;
    std::cout << "=== RLStateManager MuGainPolicy (Route B) ===" << std::endl;
    std::cout << "  rt_ref=" << mu_gain_policy_.rt_ref
              << " loss_safe=" << mu_gain_policy_.loss_safe
              << " k_up=" << mu_gain_policy_.k_up
              << " k_down=" << mu_gain_policy_.k_down << std::endl;
}

MuGainPair RLStateManager::ApplyGainSlewRate(const MuGainPair& target) {
    MuGainPair out = target;
    const double slew = mu_gain_policy_.gain_slew_max;
    if (out.mu_up > last_applied_gain_.mu_up) {
        out.mu_up = std::min(out.mu_up, last_applied_gain_.mu_up + slew);
    } else if (out.mu_up < last_applied_gain_.mu_up) {
        out.mu_up = std::max(out.mu_up, last_applied_gain_.mu_up - slew);
    }
    if (out.mu_down > last_applied_gain_.mu_down) {
        out.mu_down = std::min(out.mu_down, last_applied_gain_.mu_down + slew);
    } else if (out.mu_down < last_applied_gain_.mu_down) {
        out.mu_down = std::max(out.mu_down, last_applied_gain_.mu_down - slew);
    }
    last_applied_gain_ = out;
    return out;
}

void RLStateManager::LookupTableBias(uint32_t Rt, const MuFeedbackContext& feedback,
                                     double& up_bias, double& down_bias) const {
    up_bias = 0.0;
    down_bias = 0.0;
    if (!learner_enabled_ || !mu_learner_) {
        return;
    }
    if (auto* bandit = dynamic_cast<BanditMuLearner*>(mu_learner_)) {
        const MuState state = BuildMuState(Rt, feedback);
        const MuAction action = bandit->Act(state);
        up_bias = action.mu - 1.0;
        down_bias = std::max(0.0, 1.0 - action.mu_down);
        return;
    }
#ifdef OSCC_USE_TORCH
    if (auto* torch_mlp = dynamic_cast<TorchMLPMuLearner*>(mu_learner_)) {
        const MuState state = BuildMuState(Rt, feedback);
        const MuAction action = torch_mlp->Act(state);
        up_bias = action.mu - 1.0;
        down_bias = std::max(0.0, 1.0 - action.mu_down);
        return;
    }
#endif
    auto* table_learner = dynamic_cast<TableMuLearner*>(mu_learner_);
    if (!table_learner) {
        return;
    }
    MuState state = BuildMuState(Rt, feedback);
    const TableMuLearner::TableKey key = table_learner->MakeKey(state);
    const auto& table = table_learner->GetTable();
    auto it = table.find(key);
    if (it != table.end()) {
        up_bias = it->second.mu_up_bias;
        down_bias = it->second.mu_down_bias;
    }
}

MuGainPair RLStateManager::ComputeMuGain(uint32_t Rt, const MuFeedbackContext& feedback) {
    if (!gain_shaping_enabled_) {
        current_gain_ = MuGainPair(1.0, 1.0);
        current_mu_ = 1.0;
        return current_gain_;
    }

    MuGainPair gain = ComputeAnalyticMuGain(Rt, feedback, last_t_remain_norm_, mu_gain_policy_);

    double up_bias = 0.0;
    double down_bias = 0.0;
    LookupTableBias(Rt, feedback, up_bias, down_bias);
    gain = MergeTableBias(gain, up_bias, down_bias, mu_gain_policy_);
    gain = ApplyNetworkSafetyCap(gain, feedback, mu_feedback_policy_);
    gain = ApplyGainSlewRate(gain);

    current_gain_ = gain;
    current_mu_ = gain.EffectiveMu();
    last_feedback_mu_ = current_mu_;

    NS_LOG_DEBUG("ComputeMuGain: Rt=" << Rt << " loss=" << feedback.EffectiveLoss()
                << " t_rem_norm=" << last_t_remain_norm_
                << " mu_up=" << gain.mu_up << " mu_down=" << gain.mu_down);
    return current_gain_;
}

MuState RLStateManager::BuildMuState(uint32_t Rt, const MuFeedbackContext& feedback) const {
    MuState state;
    state.rt = static_cast<double>(Rt);
    state.loss = feedback.window_loss;
    state.burst_loss = feedback.burst_loss;
    state.delay_ema_ms = feedback.delay_ema_ms;
    state.gcc_trend = feedback.gcc_trend;
    state.t_remain_norm = last_t_remain_norm_;
    state.mu_prev = current_mu_;
    return state;
}

MuState RLStateManager::BuildMuStateForRtGroup(uint32_t Rt, double group_loss,
                                                double mu_applied) const {
    MuFeedbackContext fb = last_decision_context_;
    fb.window_loss = group_loss;
    fb.burst_loss = group_loss;
    MuState state = BuildMuState(Rt, fb);
    state.loss = group_loss;
    state.burst_loss = group_loss;
    state.mu_prev = mu_applied;
    return state;
}

double RLStateManager::ComputeRtGroupAvgReward(const RtGroup& group) const {
    return ComputeRecordAvgReward(group.reward_sum, group.packet_count,
                                  group.terminal_reward_sum, group.max_loss_rate);
}

double RLStateManager::ComputeRecordAvgReward(double reward_sum, uint32_t packet_count,
                                              double terminal_reward, double max_loss_rate) const {
    if (packet_count == 0) {
        return frame_terminal_weight_ * terminal_reward;
    }
    const double packet_avg = reward_sum / static_cast<double>(packet_count);
    const double terminal = frame_terminal_weight_ * terminal_reward;
    const double loss_penalty = group_loss_penalty_weight_ * max_loss_rate;
    return packet_avg + terminal - loss_penalty;
}

void RLStateManager::TrySubmitRtGroupLearning(uint32_t frame_id, uint32_t rt_value,
                                              double loss_rate, double max_loss_rate,
                                              double mu_used, uint32_t packet_count,
                                              double reward_sum, double terminal_reward) {
    if (!learner_update_enabled_ || !mu_learner_) {
        return;
    }
    const auto key = std::make_pair(frame_id, rt_value);
    if (submitted_experiences_.count(key) > 0) {
        return;
    }
    if (frame_terminal_rewards_.find(frame_id) == frame_terminal_rewards_.end()) {
        return;
    }

    RtGroup group;
    group.frame_id = frame_id;
    group.Rt_value = rt_value;
    group.loss_rate = loss_rate;
    group.max_loss_rate = max_loss_rate;
    group.mu_used = mu_used;
    group.packet_count = packet_count;
    group.reward_sum = reward_sum;
    group.terminal_reward_sum = terminal_reward;
    group.avg_reward = ComputeRecordAvgReward(reward_sum, packet_count, terminal_reward, max_loss_rate);
    SubmitRtGroupExperience(group, group.avg_reward);
    submitted_experiences_.insert(key);
}

void RLStateManager::SubmitRtGroupExperience(const RtGroup& group, double avg_reward) {
    if (!learner_update_enabled_ || !mu_learner_) {
        return;
    }
    MuState state = BuildMuStateForRtGroup(group.Rt_value, group.max_loss_rate, group.mu_used);
    MuAction action(current_gain_, 0.0);
    MuExperience exp(state, action, avg_reward, group.frame_id, group.Rt_value);

    mu_learner_->Observe(exp);
    mu_learner_->MaybeUpdate();
    current_mu_ = mu_learner_->CurrentMu();

    NS_LOG_INFO("MuLearner updated: Rt=" << group.Rt_value
               << ", group_loss=" << group.max_loss_rate
               << ", mu_applied=" << group.mu_used
               << ", avg_reward=" << avg_reward
               << ", " << mu_learner_->GetStatusString());
    std::cout << "[MuLearner] Rt group update: frame=" << group.frame_id
              << ", Rt=" << group.Rt_value
              << ", group_loss=" << group.max_loss_rate
              << ", mu_applied=" << group.mu_used
              << ", avg_reward=" << avg_reward
              << ", " << mu_learner_->GetStatusString() << std::endl;
}

void RLStateManager::SetDecisionContext(const MuFeedbackContext& feedback, uint32_t Rt,
                                        double t_remain_s, double frame_budget_s) {
    last_decision_context_ = feedback;
    const double rtt_s = std::max(current_rtt_.GetSeconds(), 0.001);
    const double budget_s = (frame_budget_s > rtt_s) ? frame_budget_s : std::max(rtt_s * 2.0, 0.04);
    last_t_remain_norm_ = (budget_s > 0.0) ? std::min(t_remain_s / budget_s, 1.5) : 1.0;
    (void)Rt;
}

void RLStateManager::SetMuChangeCallback(MuChangeCallback cb) {
    mu_change_callback_ = std::move(cb);
}

void RLStateManager::SetMuGainChangeCallback(MuGainChangeCallback cb) {
    mu_gain_change_callback_ = std::move(cb);
}

void RLStateManager::DecideMuAtRtGroupEnd() {
    if (!gain_shaping_enabled_) {
        return;
    }
    const uint32_t Rt = current_rt_group_.Rt_value;
    const MuGainPair gain = ComputeMuGain(Rt, last_decision_context_);
    const uint32_t gcc_bw = static_cast<uint32_t>(last_decision_context_.gcc_bw_bps);

    if (mu_gain_change_callback_ && gcc_bw > 0) {
        mu_gain_change_callback_(gain, gcc_bw);
    }
    if (mu_change_callback_) {
        mu_change_callback_(gain.EffectiveMu());
    }
}

uint32_t RLStateManager::CalculateTransmissionOpportunities(Time current_time, Time frame_deadline, 
                                                            uint32_t packet_size, double trace_bandwidth_bps) {
    Time T_remain = frame_deadline - current_time;
    if (T_remain <= Seconds(0)) {
        return 0;
    }
    
    // 发送时间用 max(传入带宽, 200kbps)，避免 gcc 偏低 → send_time 过大 → Rt 恒为 0
    const double min_bw_for_rt = 200000.0;
    const double bw_send = std::max(trace_bandwidth_bps, min_bw_for_rt);
    const double send_time_seconds = static_cast<double>(packet_size * 8) / bw_send;
    const Time packet_send_time = Seconds(send_time_seconds);

    Time available_time = T_remain - packet_send_time;
    if (available_time <= Seconds(0)) {
        return static_cast<uint32_t>(
            std::floor(T_remain.GetSeconds() / current_rtt_.GetSeconds()));
    }

    const uint32_t Rt = static_cast<uint32_t>(
        std::floor(available_time.GetSeconds() / current_rtt_.GetSeconds()));
    
    NS_LOG_DEBUG("Transmission opportunities calculation:");
    NS_LOG_DEBUG("  Current time: " << current_time.GetSeconds() << "s");
    NS_LOG_DEBUG("  Frame deadline: " << frame_deadline.GetSeconds() << "s");
    NS_LOG_DEBUG("  T_remain: " << T_remain.GetSeconds() << "s");
    NS_LOG_DEBUG("  Packet size: " << packet_size << " bytes");
    NS_LOG_DEBUG("  Trace bandwidth: " << trace_bandwidth_bps << " bps");
    NS_LOG_DEBUG("  Packet send time: " << packet_send_time.GetSeconds() << "s");
    NS_LOG_DEBUG("  Available time: " << available_time.GetSeconds() << "s");
    NS_LOG_DEBUG("  RTT: " << current_rtt_.GetSeconds() << "s");
    NS_LOG_DEBUG("  Rt: " << Rt);
    
    return Rt;
}

double RLStateManager::CalculateReward(double mu_prev, double recv_rate_bps, double trace_bandwidth_bps,
                                       double current_delay_ms, double current_loss_rate, 
                                       double miss_deadline_time, uint32_t Rt_current, uint32_t Rt_prev,
                                       uint32_t frame_id, uint32_t packet_index,
                                       double* out_p_delay, double* out_p_loss, double* out_p_mddl) {
    // 确定使用的Rt值
    uint32_t Rt_used = Rt_prev;
    if (frame_id == 0 && packet_index == 0) {
        Rt_used = 1;
    } else if (packet_index == 0 && frame_id > 0) {
        Rt_used = last_packet_Rt_;
    }

    // (1) 带宽利用率 U：使用接收速率 / 真实速率
    double U = (trace_bandwidth_bps > 0) ? (recv_rate_bps / trace_bandwidth_bps) : 0.0;
    U = std::min(std::max(U, 0.0), 1.0);
    
    // (2) 延迟惩罚 - 使用实际延迟
    double p_delay = 0.0;
    if (current_delay_ms < 30.0) {
        p_delay = current_delay_ms / 200.0;
    } else if (current_delay_ms < 80) {
        p_delay = 0.15 + current_delay_ms / 100.0;
    } else {
        p_delay = current_delay_ms / 50.0 + 0.65;
    }
    p_delay = std::min(p_delay, 1.0);
    
    // Rt越小，对延迟越敏感
    double delay_sensitivity = 1.0 + (1.0 - Rt_used / 10.0) * 0.3;
    p_delay *= delay_sensitivity;
    
    // (3) 丢包率惩罚
    double Ptget = 1.0 - max_loss_rate_;
    double Ltol;
    if (Rt_used == 0) {
        Ltol = 0.01;
    } else {
        Ltol = std::pow(1.0 - Ptget, 1.0 / Rt_used);
    }

    // 自适应丢包容忍度
    double adaptive_tolerance = Ltol * (1.0 + 0.5 * (Rt_used / 10.0));
    double p_loss = current_loss_rate / adaptive_tolerance;
    p_loss = std::min(p_loss, 1.0);
    
    // (4) 错过截止时间惩罚
    double p_mddl = 0.0;
    double rtt_seconds = current_rtt_.GetSeconds();
    
    if (packet_index == 0) {
        if (Rt_current > 0) {
            double denominator = (Rt_current - Rt_prev + 1) * rtt_seconds;
            if (denominator > 0.001) {
                p_mddl = miss_deadline_time / denominator;
                p_mddl = std::min(std::max(p_mddl, 0.0), 1.0);
            }
        }
    } else {
        uint32_t Rt_frame_first = Rt_current + packet_index;
        if (Rt_frame_first > 0) {
            double denominator = (Rt_frame_first - Rt_prev + 1) * rtt_seconds;
            if (denominator > 0.001) {
                p_mddl = miss_deadline_time / denominator;
                p_mddl = std::min(std::max(p_mddl, 0.0), 1.0);
            }
        }
    }

    // double U_weight = 10.0;
    // double delay_weight = 2.5;
    // double loss_weight = 10;
    // double mddl_weight = 10.0;
    double U_weight = 0.1;
    double delay_weight = 0.2;
    double loss_weight = 0.3;
    double mddl_weight = 0.3;

    double reward = U_weight * U 
                  - delay_weight * p_delay 
                  - loss_weight * p_loss 
                  - mddl_weight * p_mddl;

    if (out_p_delay) {
        *out_p_delay = p_delay;
    }
    if (out_p_loss) {
        *out_p_loss = p_loss;
    }
    if (out_p_mddl) {
        *out_p_mddl = p_mddl;
    }

    NS_LOG_DEBUG("Rt_used: " << Rt_used << ", mu_prev: " << mu_prev << ", recv_rate_bps: " << recv_rate_bps << ", U: " << U);
    NS_LOG_DEBUG("p_delay: " << p_delay << ", p_loss: " << p_loss << ", p_mddl: " << p_mddl);
    
    return reward;
}

void RLStateManager::RecordPacketState(uint32_t frame_id, uint32_t packet_index, double mu_used,
                                       uint32_t Rt, double loss_rate, double reward,
                                       Time send_time, Time recivied_time, Time deadline,
                                       double bandwidth_utilization, double p_delay, 
                                       double p_loss, double p_mddl, double current_delay_ms) {
    PacketStateRecord record;
    record.frame_id = frame_id;
    record.packet_index = packet_index;
    record.mu_used = mu_used;
    record.Rt = Rt;
    record.loss_rate = loss_rate;
    record.reward = reward;
    record.send_time = send_time;
    record.recivied_time = recivied_time;
    record.deadline = deadline;
    record.bandwidth_utilization = bandwidth_utilization;
    record.p_delay_value = p_delay;
    record.p_loss_value = p_loss;
    record.p_mddl_value = p_mddl;
    record.current_delay = current_delay_ms;
    
    packet_records_.push_back(record);
    last_packet_Rt_ = Rt;
    
    AddPacketToRtGroup(frame_id, packet_index, Rt, loss_rate, reward, send_time, mu_used);
    
    NS_LOG_INFO("Recorded REAL packet state: frame=" << frame_id << ", packet=" << packet_index
               << ", mu=" << mu_used << ", Rt=" << Rt << ", loss_rate=" << loss_rate 
               << ", reward=" << reward << ", send_time=" << send_time.GetSeconds() 
               << "s, recv_time=" << recivied_time.GetSeconds() 
               << "s, delay=" << current_delay_ms << "ms");
}

void RLStateManager::AddPacketToRtGroup(uint32_t frame_id, uint32_t packet_index, uint32_t Rt, 
                                        double loss_rate, double reward, Time send_time, double mu_used) {
    if (current_rt_group_.frame_id != frame_id || current_rt_group_.Rt_value != Rt) {
        if (current_rt_group_.packet_count > 0) {
            FinalizeCurrentRtGroup();
        }
        
        current_rt_group_.frame_id = frame_id;
        current_rt_group_.Rt_value = Rt;
        current_rt_group_.loss_rate = loss_rate;
        current_rt_group_.max_loss_rate = loss_rate;
        current_rt_group_.mu_used = mu_used;
        current_rt_group_.avg_reward = 0.0;
        current_rt_group_.packet_count = 0;
        current_rt_group_.reward_sum = 0.0;
        current_rt_group_.start_time = send_time;
    }
    
    current_rt_group_.packet_count++;
    current_rt_group_.reward_sum += reward;
    current_rt_group_.loss_rate = loss_rate;
    current_rt_group_.max_loss_rate = std::max(current_rt_group_.max_loss_rate, loss_rate);
    current_rt_group_.end_time = send_time;
}

void RLStateManager::AddFrameTerminalReward(uint32_t frame_id, double terminal_reward) {
    frame_terminal_rewards_[frame_id] = terminal_reward;

    if (current_rt_group_.packet_count > 0 && current_rt_group_.frame_id == frame_id) {
        current_rt_group_.terminal_reward_sum = terminal_reward;
        current_rt_group_.avg_reward = ComputeRtGroupAvgReward(current_rt_group_);
    }

    for (auto& record : rt_group_records_) {
        if (record.frame_id != frame_id) {
            continue;
        }
        record.terminal_reward = terminal_reward;
        record.avg_reward = ComputeRecordAvgReward(
            record.reward_sum, record.packet_count, record.terminal_reward, record.loss_rate);
        TrySubmitRtGroupLearning(record.frame_id, record.Rt_value, record.loss_rate,
                                 record.loss_rate, record.mu_used, record.packet_count,
                                 record.reward_sum, record.terminal_reward);
    }
}

void RLStateManager::FinalizeCurrentRtGroup() {
    if (current_rt_group_.packet_count > 0) {
        const auto term_it = frame_terminal_rewards_.find(current_rt_group_.frame_id);
        if (term_it != frame_terminal_rewards_.end()) {
            current_rt_group_.terminal_reward_sum = term_it->second;
        }
        current_rt_group_.avg_reward = ComputeRtGroupAvgReward(current_rt_group_);
        
        RtGroupRewardRecord record(
            current_rt_group_.frame_id,
            current_rt_group_.Rt_value,
            current_rt_group_.max_loss_rate,
            current_rt_group_.mu_used,
            current_rt_group_.avg_reward,
            current_rt_group_.packet_count,
            current_rt_group_.start_time,
            current_rt_group_.end_time,
            current_rt_group_.reward_sum,
            current_rt_group_.terminal_reward_sum
        );
        
        rt_group_records_.push_back(record);
        
        NS_LOG_INFO("Finalized Rt group: frame=" << record.frame_id 
                   << ", Rt=" << record.Rt_value 
                   << ", mu_used=" << record.mu_used
                   << ", packets=" << record.packet_count
                   << ", avg_reward=" << record.avg_reward
                   << ", group_loss=" << current_rt_group_.max_loss_rate);
        
        TrySubmitRtGroupLearning(record.frame_id, record.Rt_value, record.loss_rate,
                                 current_rt_group_.max_loss_rate, record.mu_used,
                                 record.packet_count, record.reward_sum, record.terminal_reward);
        if (learner_enabled_ && mu_learner_) {
            DecideMuAtRtGroupEnd();
        }
        else if (oscc_enabled_ && oscc_controller_) {
            oscc_controller_->OnRtGroupComplete(
                current_rt_group_.frame_id,
                current_rt_group_.Rt_value,
                current_rt_group_.loss_rate
            );
            current_mu_ = oscc_controller_->GetCurrentMu();
            NS_LOG_DEBUG("OSCC: Updated mu to " << current_mu_ << " after Rt group complete");
        }
    }
    
    // 重置当前Rt组
    current_rt_group_ = RtGroup();
}

void RLStateManager::OutputStateRecords(const std::string& filename_prefix, double initial_mu, double initial_loss_rate) {
    std::string filename = filename_prefix + "_mu=" + std::to_string(initial_mu) + 
                          "_L=" + std::to_string(initial_loss_rate) + "_RL_log.csv";
    
    std::ofstream file(filename);
    if (!file.is_open()) {
        NS_LOG_ERROR("Cannot open RL log file: " << filename);
        return;
    }
    
    file << "frame_id,packet_index,mu_used,Rt,loss_rate,reward,send_time,recivied_time,deadline,"
         << "bandwidth_utilization,p_delay,p_loss,p_mddl,current_delay" << std::endl;
    
    std::vector<PacketStateRecord> sorted_records = packet_records_;
    std::sort(sorted_records.begin(), sorted_records.end(), 
             [](const PacketStateRecord& a, const PacketStateRecord& b) {
                 return a.send_time < b.send_time;
             });
    
    for (const auto& record : sorted_records) {
        file << record.frame_id << ","
             << record.packet_index << ","
             << record.mu_used << ","
             << record.Rt << ","
             << record.loss_rate << ","
             << record.reward << ","
             << record.send_time.GetSeconds() << ","
             << record.recivied_time.GetSeconds() << ","
             << record.deadline.GetSeconds() << ","
             << record.bandwidth_utilization << ","
             << record.p_delay_value << ","
             << record.p_loss_value << ","
             << record.p_mddl_value << ","
             << record.current_delay << std::endl;
    }
    
    file.close();
    
    NS_LOG_INFO("RL state records saved to: " << filename << " with " << packet_records_.size() << " REAL records");
    
    if (packet_records_.empty()) {
        std::cout << "WARNING: No RL state records were generated!" << std::endl;
        std::cout << "This means no real packets were processed." << std::endl;
    } else {
        std::cout << "Successfully recorded " << packet_records_.size() << " REAL RL state entries" << std::endl;
    }
}

void RLStateManager::OutputRtGroupRewards(const std::string& filename_prefix, double initial_mu, double initial_loss_rate) {
    FinalizeCurrentRtGroup();
    
    std::string filename = filename_prefix + "_mu=" + std::to_string(initial_mu) + 
                          "_L=" + std::to_string(initial_loss_rate) + "_Frame-Rt-Reward.csv";
    
    std::ofstream file(filename);
    if (!file.is_open()) {
        NS_LOG_ERROR("Cannot open Rt group reward file: " << filename);
        return;
    }
    
    file << "# Rt Group Reward Records" << std::endl;
    file << "# Initial mu: " << initial_mu << std::endl;
    file << "# Initial loss rate: " << initial_loss_rate << std::endl;
    file << "# Learner enabled: " << (learner_enabled_ ? "yes" : "no") << std::endl;
    if (learner_enabled_ && mu_learner_) {
        file << "# Learner final status: " << mu_learner_->GetStatusString() << std::endl;
        file << "# Learner theta_norm: " << mu_learner_->GetThetaNorm() << std::endl;
        file << "# Learner baseline: " << mu_learner_->GetBaseline() << std::endl;
    }
    file << "#" << std::endl;
    
    file << "frame_id,Rt_value,loss_rate,mu_used,avg_reward,packet_count,start_time,end_time,reward_sum,terminal_reward" << std::endl;
    
    for (const auto& record : rt_group_records_) {
        file << record.frame_id << ","
             << record.Rt_value << ","
             << record.loss_rate << ","
             << record.mu_used << ","
             << record.avg_reward << ","
             << record.packet_count << ","
             << record.start_time.GetSeconds() << ","
             << record.end_time.GetSeconds() << ","
             << record.reward_sum << ","
             << record.terminal_reward << std::endl;
    }
    
    file.close();
    
    NS_LOG_INFO("Rt group reward records saved to: " << filename << " with " 
               << rt_group_records_.size() << " Rt groups");
    
    if (rt_group_records_.empty()) {
        std::cout << "WARNING: No Rt group reward records were generated!" << std::endl;
    } else {
        std::cout << "Successfully recorded " << rt_group_records_.size() << " Rt group reward entries" << std::endl;
        
        std::cout << "First few Rt group records:" << std::endl;
        int count = 0;
        for (const auto& record : rt_group_records_) {
            if (count++ >= 5) break;
            std::cout << "  Frame " << record.frame_id 
                      << ", Rt=" << record.Rt_value 
                      << ", μ=" << record.mu_used
                      << ", Reward=" << record.avg_reward 
                      << ", Packets=" << record.packet_count << std::endl;
        }
        
        if (learner_enabled_ && mu_learner_) {
            std::cout << "Learner final status: " << mu_learner_->GetStatusString() << std::endl;
        }
    }
}

void RLStateManager::OutputLearnerLog(const std::string& filename_prefix, double initial_mu, double initial_loss_rate) {
    if (!mu_learner_) {
        std::cout << "[RLStateManager] Cannot output learner log: learner not set" << std::endl;
        return;
    }
    
    std::string filename = filename_prefix + "_mu=" + std::to_string(initial_mu) + 
                          "_L=" + std::to_string(initial_loss_rate) + "_learner_state.csv";
    
    std::ofstream file(filename);
    if (!file.is_open()) {
        NS_LOG_ERROR("Cannot open learner log file: " << filename);
        return;
    }
    
    file << "# MuLearner State Log" << std::endl;
    file << "# Initial mu: " << initial_mu << std::endl;
    file << "# Initial loss rate: " << initial_loss_rate << std::endl;
    file << "# Group loss penalty alpha: " << group_loss_penalty_weight_ << std::endl;
    file << "# Final status: " << mu_learner_->GetStatusString() << std::endl;
    file << "#" << std::endl;
    
    file << "metric,value" << std::endl;
    file << "theta_norm," << mu_learner_->GetThetaNorm() << std::endl;
    file << "baseline," << mu_learner_->GetBaseline() << std::endl;
    file << "current_mu," << mu_learner_->CurrentMu() << std::endl;
    file << "total_rt_groups," << rt_group_records_.size() << std::endl;
    
    TableMuLearner* table_learner = dynamic_cast<TableMuLearner*>(mu_learner_);
    if (table_learner) {
        file << "learner_type,table" << std::endl;
        file << "table_cells," << table_learner->GetTableSize() << std::endl;
        file << "table_updates," << table_learner->GetUpdateCount() << std::endl;
        file << "loss_bin_size," << table_learner->GetConfig().loss_bin_size << std::endl;
        file << "initial_mu," << table_learner->GetConfig().initial_mu << std::endl;
        file << "learning_rate," << table_learner->GetConfig().learning_rate << std::endl;
        file << "model_path," << table_learner->GetModelPath() << std::endl;

        std::string table_file = filename_prefix + "_mu=" + std::to_string(initial_mu) +
                                 "_L=" + std::to_string(initial_loss_rate) + "_mu_table.csv";
        table_learner->OutputTableCsv(table_file);
        // 仅在线更新模式才写回种子矩阵文件，避免 lookup-only 覆盖用户手工矩阵
        if (table_learner->GetConfig().table_update_enabled &&
            !table_learner->GetModelPath().empty()) {
            table_learner->SaveTableCsv(table_learner->GetModelPath());
            std::cout << "[RLStateManager] Updated seed matrix: "
                      << table_learner->GetModelPath() << std::endl;
        } else if (!table_learner->GetModelPath().empty()) {
            std::cout << "[RLStateManager] Lookup-only: seed matrix NOT modified ("
                      << table_learner->GetModelPath() << ")" << std::endl;
        }
    }

    BanditMuLearner* bandit = dynamic_cast<BanditMuLearner*>(mu_learner_);
    if (bandit) {
        bandit->EndEpisode();
        const auto& theta = bandit->GetTheta();
        file << "learner_type,bandit" << std::endl;
        file << "bandit_updates," << bandit->GetUpdateCount() << std::endl;
        file << "model_path," << bandit->GetModelPath() << std::endl;
        for (size_t i = 0; i < theta.size(); ++i) {
            file << "theta_" << i << "," << theta[i] << std::endl;
        }
        file << "exploration_sigma," << bandit->GetConfig().exploration_sigma << std::endl;
        file << "learning_rate," << bandit->GetConfig().learning_rate << std::endl;
        file << "last_surrogate_loss," << bandit->GetLastSurrogateLoss() << std::endl;
        std::string trace_file = filename_prefix + "_mu=" + std::to_string(initial_mu) +
                                 "_L=" + std::to_string(initial_loss_rate) + "_learner_training_trace.csv";
        bandit->OutputTrainingTraceCsv(trace_file);
        if (bandit->GetConfig().table_update_enabled && !bandit->GetModelPath().empty()) {
            bandit->SaveThetaCsv(bandit->GetModelPath());
            std::cout << "[RLStateManager] Updated bandit theta: "
                      << bandit->GetModelPath() << std::endl;
        } else if (!bandit->GetModelPath().empty()) {
            std::cout << "[RLStateManager] Lookup-only: bandit theta NOT modified ("
                      << bandit->GetModelPath() << ")" << std::endl;
        }
    }
    
#ifdef OSCC_USE_TORCH
    // 尝试输出 TorchMLPMuLearner 特定参数
    TorchMLPMuLearner* torch_mlp = dynamic_cast<TorchMLPMuLearner*>(mu_learner_);
    if (torch_mlp) {
        file << "learner_type,torch_mlp" << std::endl;
        file << "network_structure,2-16-8-1" << std::endl;
        file << "update_count," << torch_mlp->GetUpdateCount() << std::endl;
        file << "last_loss," << torch_mlp->GetLastLoss() << std::endl;
        file << "exploration_sigma," << torch_mlp->GetConfig().exploration_sigma << std::endl;
        file << "learning_rate," << torch_mlp->GetConfig().learning_rate << std::endl;
        file << "grad_clip," << torch_mlp->GetConfig().grad_clip << std::endl;
    }
#endif
    
    file.close();
    
    NS_LOG_INFO("Learner state log saved to: " << filename);
    std::cout << "[RLStateManager] Learner state log saved to: " << filename << std::endl;
    std::cout << "  Final learner status: " << mu_learner_->GetStatusString() << std::endl;
}

void RLStateManager::SetCurrentMu(double mu) {
    current_mu_ = mu;
}

void RLStateManager::SetMu(double mu) {
    // Enforce tighter mu range to avoid extreme scaling; clamp to [0.9, 1.1]
    double clamped = std::max(0.9, std::min(1.1, mu));
    current_mu_ = clamped;
    NS_LOG_DEBUG("RLStateManager: mu set to " << current_mu_ << " (requested=" << mu << ")");
}

void RLStateManager::UpdateNetworkState(double delay_ms, double loss_rate, Time rtt) {
    current_delay_ = delay_ms;
    current_loss_rate_ = loss_rate;
    current_rtt_ = rtt;
    NS_LOG_DEBUG("Network state updated: delay=" << delay_ms << "ms, loss_rate=" << loss_rate 
               << ", RTT=" << rtt.GetMilliSeconds() << "ms");
}

void RLStateManager::SetCurrentLossRate(double loss_rate) {
    current_loss_rate_ = loss_rate;
    NS_LOG_INFO("RLStateManager current_loss_rate updated to: " << current_loss_rate_);
}

void RLStateManager::SetOSCCController(OSCCController* controller) {
    oscc_controller_ = controller;
    oscc_enabled_ = (controller != nullptr);
    NS_LOG_INFO("RLStateManager: OSCCController " << (oscc_enabled_ ? "enabled" : "disabled"));
    if (oscc_enabled_) {
        std::cout << "[RLStateManager] OSCC enabled, will use dynamic mu from OSCCController" << std::endl;
    }
}

bool RLStateManager::IsOSCCEnabled() const {
    return oscc_enabled_ && oscc_controller_ != nullptr;
}

double RLStateManager::GetAdaptiveMu(uint32_t frame_id, uint32_t Rt) {
    if (oscc_enabled_ && oscc_controller_) {
        double oscc_mu = oscc_controller_->GetMuForPacket(frame_id, Rt);
        current_mu_ = oscc_mu;
        return oscc_mu;
    }
    return current_mu_;
}

void RLStateManager::NotifyRtGroupComplete(uint32_t frame_id, uint32_t Rt, double loss) {
    if (oscc_enabled_ && oscc_controller_) {
        oscc_controller_->OnRtGroupComplete(frame_id, Rt, loss);
        current_mu_ = oscc_controller_->GetCurrentMu();
    }
}

void RLStateManager::SetMuLearner(IMuLearner* learner, bool enable_updates) {
    mu_learner_ = learner;
    learner_enabled_ = (learner != nullptr);
    learner_update_enabled_ = learner_enabled_ && enable_updates;
    NS_LOG_INFO("RLStateManager: MuLearner " << (learner_enabled_ ? "enabled" : "disabled")
               << ", updates=" << (learner_update_enabled_ ? "on" : "off"));
    if (learner_enabled_) {
        std::cout << "[RLStateManager] MuLearner "
                  << (learner_update_enabled_ ? "lookup+update" : "lookup-only (no table update)")
                  << std::endl;
    }
}

bool RLStateManager::IsLearnerEnabled() const {
    return learner_enabled_ && mu_learner_ != nullptr;
}

double RLStateManager::GetLearnerMu(uint32_t Rt, double loss_rate,
                                    double gcc_bw_bps, double link_trace_bw_bps) {
    MuFeedbackContext feedback;
    feedback.window_loss = loss_rate;
    feedback.burst_loss = loss_rate;
    feedback.delay_ms = current_delay_;
    feedback.delay_ema_ms = current_delay_;
    feedback.gcc_bw_bps = gcc_bw_bps;
    (void)link_trace_bw_bps;
    return GetLearnerMu(Rt, feedback);
}

double RLStateManager::GetLearnerMu(uint32_t Rt, const MuFeedbackContext& feedback) {
    ComputeMuGain(Rt, feedback);
    return current_mu_;
}

std::string RLStateManager::GetLearnerStatus() const {
    if (mu_learner_) {
        return mu_learner_->GetStatusString();
    }
    return "Learner not set";
}

} // namespace oscc