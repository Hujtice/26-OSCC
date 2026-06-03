#include "qoe_manager.h"
#include "ns3/log.h"
#include "ns3/simulator.h"
#include <algorithm>

namespace oscc {

NS_LOG_COMPONENT_DEFINE("QoEManager");

QoEIntegrationManager::QoEIntegrationManager() 
        : oscc_controller_(nullptr), rl_manager_(nullptr), bw_changer_(nullptr), 
            webrtc_sender_(nullptr), mu_learner_(nullptr), use_learner_(false),
            ema_recv_rate_bps_(0.0), ema_alpha_(0.2) {}

void QoEIntegrationManager::SetOSCCController(OSCCController* controller) {
    oscc_controller_ = controller;
}

void QoEIntegrationManager::SetRLStateManager(RLStateManager* manager) {
    rl_manager_ = manager;
}

void QoEIntegrationManager::SetBandwidthChanger(BandwidthChanger* changer) {
    bw_changer_ = changer;
}

void QoEIntegrationManager::SetWebrtcSender(Ptr<WebrtcSender> sender) {
    webrtc_sender_ = sender;
}

bool QoEIntegrationManager::UseGccLossProbe() const {
    return oscc_controller_ != nullptr && oscc_controller_->IsLossProbeEnabled();
}

void QoEIntegrationManager::SetMuLearner(IMuLearner* learner, bool use_learner) {
    mu_learner_ = learner;
    use_learner_ = (learner != nullptr) && use_learner;
    NS_LOG_INFO("QoEIntegrationManager: MuLearner " << (use_learner_ ? "enabled" : "disabled"));
    if (use_learner_) {
        std::cout << "[QoEIntegrationManager] MuLearner enabled for mu decisions" << std::endl;
    }
}

double QoEIntegrationManager::ComputeGccTrend() const {
    if (bandwidth_history_.size() < 4) {
        return 0.0;
    }

    std::vector<double> samples;
    for (auto it = bandwidth_history_.rbegin();
         it != bandwidth_history_.rend() && samples.size() < 6;
         ++it) {
        if (it->gcc_bandwidth > 0.0) {
            samples.push_back(it->gcc_bandwidth);
        }
    }
    if (samples.size() < 4) {
        return 0.0;
    }

    const size_t half = samples.size() / 2;
    double recent_sum = 0.0;
    double older_sum = 0.0;
    for (size_t i = 0; i < half; ++i) {
        recent_sum += samples[i];
        older_sum += samples[i + half];
    }
    const double recent_avg = recent_sum / static_cast<double>(half);
    const double older_avg = older_sum / static_cast<double>(half);
    if (older_avg <= 0.0) {
        return 0.0;
    }
    return (recent_avg - older_avg) / older_avg;
}

void QoEIntegrationManager::UpdateDelayEma(double delay_ms) {
    if (ema_delay_ms_ <= 0.0) {
        ema_delay_ms_ = delay_ms;
    } else {
        ema_delay_ms_ = delay_ema_alpha_ * delay_ms +
                        (1.0 - delay_ema_alpha_) * ema_delay_ms_;
    }
}

void QoEIntegrationManager::ResolveLossForMuLookup(double& window_loss,
                                                   double& burst_loss) const {
    window_loss = 0.01;
    burst_loss = 0.01;
    if (bw_changer_) {
        window_loss = bw_changer_->GetLossAtTime(Simulator::Now().GetMilliSeconds());
    }
    if (UseGccLossProbe() && oscc_controller_->GetLossWindowSampleCount() > 0) {
        window_loss = oscc_controller_->GetCurrentWindowLoss();
        burst_loss = oscc_controller_->GetBurstWindowLoss();
    } else {
        burst_loss = window_loss;
    }
}

MuFeedbackContext QoEIntegrationManager::BuildMuFeedbackContext(Time now, double gcc_bw,
                                                                double delay_ms) const {
    MuFeedbackContext feedback;
    ResolveLossForMuLookup(feedback.window_loss, feedback.burst_loss);
    feedback.delay_ms = delay_ms;
    feedback.delay_ema_ms = (ema_delay_ms_ > 0.0) ? ema_delay_ms_ : delay_ms;
    feedback.gcc_bw_bps = gcc_bw;
    feedback.gcc_trend = ComputeGccTrend();
    return feedback;
}

void QoEIntegrationManager::ApplyMuToSender(double mu) {
    if (!webrtc_sender_) {
        return;
    }
    // MuLearner：μ 由 RL/查表决策；通过 SetMuPassive 映射为 target=gcc×μ（不另加时间窗压制）
    const bool use_table_learner =
        rl_manager_ && rl_manager_->IsLearnerEnabled();
    if (use_table_learner) {
        webrtc_sender_->SetMuPassive(mu);
    } else {
        webrtc_sender_->UpdateMuDynamic(mu);
    }
}

void QoEIntegrationManager::MaybeRefreshMu(Time now, double gcc_bw, uint32_t Rt) {
    // Route A：μ 在 Rt 组边界统一决策，不在带宽记录路径刷新
    if (use_learner_ && rl_manager_ && rl_manager_->IsLearnerEnabled()) {
        return;
    }
    if (refreshing_mu_ || !use_learner_ || !rl_manager_ || !rl_manager_->IsLearnerEnabled()) {
        return;
    }
    if (gcc_bw <= 0.0) {
        return;
    }
    refreshing_mu_ = true;
    const double delay_ms = rl_manager_->GetCurrentDelay();
    const MuFeedbackContext feedback = BuildMuFeedbackContext(now, gcc_bw, delay_ms);
    const double mu_prev = rl_manager_->GetCurrentMu();
    const double learner_mu = rl_manager_->GetLearnerMu(Rt, feedback);
    if (std::abs(learner_mu - mu_prev) > 0.001) {
        ApplyMuToSender(learner_mu);
        NS_LOG_DEBUG("MuLearner: Refreshed mu=" << learner_mu << " at t="
                    << now.GetSeconds() << "s, Rt=" << Rt
                    << ", eff_loss=" << feedback.EffectiveLoss());
    }
    refreshing_mu_ = false;
}

void QoEIntegrationManager::OnPacketReceived(const FramePacketInfo& info, const FrameStatistics& frame_stats) {
    if (!rl_manager_) return;
    
    Time now = Simulator::Now();
    Time send_time = MilliSeconds(info.send_time_ms);
    double delay_ms = (now - send_time).GetMilliSeconds();
    if (delay_ms < 0) delay_ms = 0;

    const uint32_t ts_ms = now.GetMilliSeconds();
    double window_loss = 0.01;
    double burst_loss = 0.01;
    ResolveLossForMuLookup(window_loss, burst_loss);
    const double trace_loss = std::max(window_loss, burst_loss);
    double trace_rtt = 30.0;
    double trace_bw = 20000000.0;
    
    if (bw_changer_) {
        trace_rtt = bw_changer_->GetRTTAtTime(ts_ms);
    }

    UpdateDelayEma(delay_ms);
    rl_manager_->UpdateNetworkState(delay_ms, trace_loss, MilliSeconds(trace_rtt));
    
    // 优先使用平滑后的GCC带宽
    double smoothed_bw = GetSmoothedGccBandwidth(now, 5);
    if (smoothed_bw > 0) {
        trace_bw = smoothed_bw;
    } else if (bw_changer_) {
        trace_bw = bw_changer_->GetTraceBandwidthAtTime(ts_ms);
    }
    
    // 获取GCC带宽
    double gcc_bw = GetNearestGccBandwidth(now);
    if (gcc_bw <= 0) gcc_bw = trace_bw * 0.7;
    
    // Use GCC-reported original bandwidth (gcc_bw) for Rt calculation to avoid
    // inflated Rt when scaled bandwidth or trace bandwidth is used.
    uint32_t Rt = rl_manager_->CalculateTransmissionOpportunities(now, frame_stats.playout_deadline, 
                                                                info.packet_size, gcc_bw);
    last_rt_for_mu_ = Rt;
    
    double mu = rl_manager_->GetCurrentMu();

    // Route A：每包只更新决策上下文；μ 在 Rt 组边界由 RLStateManager 决策
    if (use_learner_ && rl_manager_->IsLearnerEnabled()) {
        const MuFeedbackContext feedback =
            BuildMuFeedbackContext(now, gcc_bw, delay_ms);
        const double t_remain_s =
            std::max((frame_stats.playout_deadline - now).GetSeconds(), 0.0);
        rl_manager_->SetDecisionContext(feedback, Rt, t_remain_s);
    }
    // 回退到OSCC（仍可按包更新）
    else if (oscc_controller_ && oscc_controller_->IsEnabled()) {
        double oscc_mu = oscc_controller_->GetMuForPacket(info.frame_id, Rt);
        if (std::abs(oscc_mu - mu) > 0.001) {
            mu = oscc_mu;
            rl_manager_->SetMu(mu);
            ApplyMuToSender(mu);
        }
    }
    
    // 计算奖励
    uint32_t packet_idx = info.is_first_packet ? 0 : 1;
    
    double miss_deadline_time = 0.0;
    if (now > frame_stats.playout_deadline) {
        miss_deadline_time = (now - frame_stats.playout_deadline).GetSeconds();
    }

    double recv_duration_s = std::max(delay_ms / 1000.0, 0.001);
    double instant_recv_rate_bps = (static_cast<double>(frame_stats.frame_size) * 8.0) / recv_duration_s;
    // 更新 EMA 平滑接收速率
    if (ema_recv_rate_bps_ <= 0.0) ema_recv_rate_bps_ = instant_recv_rate_bps;
    else ema_recv_rate_bps_ = ema_alpha_ * instant_recv_rate_bps + (1.0 - ema_alpha_) * ema_recv_rate_bps_;
    double recv_rate_bps = ema_recv_rate_bps_;
    double bw_util = (trace_bw > 0) ? (recv_rate_bps / trace_bw) : 0.0;
    if (bw_util < 0.0) bw_util = 0.0;
    if (bw_util > 1.0) bw_util = 1.0;

    double p_delay = 0.0;
    double p_loss = 0.0;
    double p_mddl = 0.0;
    double reward = rl_manager_->CalculateReward(mu, recv_rate_bps, trace_bw, delay_ms, trace_loss, 
                                                miss_deadline_time, Rt, rl_manager_->GetLastPacketRt(), 
                                                info.frame_id, packet_idx,
                                                &p_delay, &p_loss, &p_mddl);
    
    rl_manager_->RecordPacketState(info.frame_id, packet_idx, mu, Rt, trace_loss, reward, 
                                   send_time, now, frame_stats.playout_deadline, 
                                   bw_util, p_delay, p_loss, p_mddl, delay_ms);
}

void QoEIntegrationManager::OnFrameComplete(const FrameStatistics& stats) {
    // 计算QoE指标
    double bandwidth_utilization = 0.5;
    double trace_bw = 20000000.0;
    if (!bandwidth_history_.empty()) {
         BandwidthRecord bw_record = bandwidth_history_.back();
            trace_bw = bw_record.trace_bandwidth;
            if (bw_record.trace_bandwidth > 0) {
                // 使用 EMA 平滑速率作为带宽利用率的分子，避免单帧突发导致比值异常
                if (ema_recv_rate_bps_ > 0.0) {
                    bandwidth_utilization = ema_recv_rate_bps_ / bw_record.trace_bandwidth;
                } else {
                    double frame_duration_s = std::max((stats.receive_complete_time - stats.send_time).GetSeconds(), 0.02);
                    double instant_recv_rate_bps = (static_cast<double>(stats.frame_size) * 8.0) / frame_duration_s;
                    bandwidth_utilization = instant_recv_rate_bps / bw_record.trace_bandwidth;
                }
            }
    }
    if (bandwidth_utilization < 0.0) bandwidth_utilization = 0.0;
    if (bandwidth_utilization > 1.0) bandwidth_utilization = 1.0;
    
    double qoe_recv = 100.0 * bandwidth_utilization;
    
    double actual_loss = 0.01;
    if (UseGccLossProbe() && oscc_controller_->GetLossWindowSampleCount() > 0) {
        actual_loss = oscc_controller_->GetCurrentWindowLoss();
    } else if (bw_changer_) {
        actual_loss = bw_changer_->GetLossAtTime(Simulator::Now().GetMilliSeconds());
    }
    double qoe_loss = 100.0 * (1.0 - actual_loss);
    
    double ddl_miss_rate = stats.played_on_time ? 0.0 : 1.0;
    double qoe_ddl = 100.0 * (1.0 - ddl_miss_rate);
    
    double frame_delay_ms = (stats.receive_complete_time - stats.send_time).GetMilliSeconds();
    double qoe_delay = 100.0;
    if (frame_delay_ms > 400) qoe_delay = 0;
    else if (frame_delay_ms > 50) qoe_delay = 100 - (frame_delay_ms - 50) * (100.0 / 350.0);
    
    double qoe = 0.2 * qoe_recv + 0.2 * qoe_delay + 0.3 * qoe_loss + 0.3 * qoe_ddl;

    // 帧级终局奖励：把跳帧/超时作为终局信号，而不是仅靠包级 p_mddl
    double terminal_reward = 0.0;
    double frame_budget_ms = std::max(static_cast<double>((stats.playout_deadline - stats.send_time).GetMilliSeconds()), 1.0);
    bool frame_missed = stats.skipped || !stats.played_on_time || !stats.is_complete;
    if (!frame_missed) {
        double slack_ms = std::max(static_cast<double>((stats.playout_deadline - stats.receive_complete_time).GetMilliSeconds()), 0.0);
        double slack_ratio = std::min(slack_ms / frame_budget_ms, 1.0);
        terminal_reward = 0.5 + 0.5 * slack_ratio;
    } else {
        double lateness_ms = 0.0;
        if (stats.is_complete) {
            lateness_ms = std::max(static_cast<double>((stats.receive_complete_time - stats.playout_deadline).GetMilliSeconds()), 0.0);
        } else {
            lateness_ms = std::max(static_cast<double>((Simulator::Now() - stats.playout_deadline).GetMilliSeconds()), 0.0);
        }
        double miss_ratio = std::min(lateness_ms / frame_budget_ms, 1.0);
        terminal_reward = -1.5 - 3.0 * miss_ratio;
        if (stats.skipped) {
            terminal_reward -= 1.0;
        }
    }

    if (rl_manager_) {
        rl_manager_->AddFrameTerminalReward(stats.frame_id, terminal_reward);
    }

    if (oscc_controller_) {
        oscc_controller_->OnFrameComplete(stats.frame_id, qoe, bandwidth_utilization, (100-qoe_loss)/100.0,
                                          frame_delay_ms, frame_delay_ms, ddl_miss_rate,
                                          qoe_recv, qoe_delay, qoe_loss, qoe_ddl);
        if (rl_manager_) {
            rl_manager_->SetMu(oscc_controller_->GetCurrentMu());
        }
    }

    // 也记录到本地缓存，便于仿真结束统一导出（即使 OSCC 被禁用也能输出）
    FrameQoEDetail d;
    d.frame_id = stats.frame_id;
    d.bandwidth_utilization = bandwidth_utilization;
    d.loss_rate = (100 - qoe_loss) / 100.0;
    d.delay_metric = frame_delay_ms;
    d.delay_avg = frame_delay_ms;
    d.ddl_miss_rate = ddl_miss_rate;
    d.qoe_recv = qoe_recv;
    d.qoe_delay = qoe_delay;
    d.qoe_loss = qoe_loss;
    d.qoe_ddl = qoe_ddl;
    d.qoe = qoe;
    d.mu = oscc_controller_ ? oscc_controller_->GetCurrentMu() : rl_manager_ ? rl_manager_->GetCurrentMu() : 1.0;
    d.timestamp = Simulator::Now();
    // Use a separate container to avoid changing existing bandwidth_history_ type; create static local map
    static std::deque<FrameQoEDetail> local_qoe_cache;
    local_qoe_cache.push_back(d);
    // attach to oscc_controller if available (so its OutputFrameQoE also shows data)
    if (oscc_controller_) {
        // noop here; oscc_controller_ records separately
    }
}

void QoEIntegrationManager::OutputFrameQoE(const std::string& filename) const {
    // Try to read OSCC's cache first if available
    if (oscc_controller_) {
        oscc_controller_->OutputFrameQoE(filename);
        return;
    }
    // Fallback: write header only
    std::ofstream file(filename);
    if (!file.is_open()) {
        NS_LOG_ERROR("Cannot open QoE file: " << filename);
        return;
    }
    file << "frame_id,bandwidth_utilization,loss_rate,delay_metric,delay_avg,ddl_miss_rate,"
         << "qoe_recv,qoe_delay,qoe_loss,qoe_ddl,qoe,mu,timestamp_s" << std::endl;
    file.close();
    NS_LOG_INFO("QoE fallback saved to: " << filename);
}

void QoEIntegrationManager::OnRtpSeqReceived(uint32_t seq) {
    if (!UseGccLossProbe()) {
        return;
    }
    // 与 WebrtcTrace::OnReceiptPktInfo 相同：seq 跳跃计为丢包
    if (seq >= rtp_expect_seq_) {
        const uint32_t gap = seq - rtp_expect_seq_;
        for (uint32_t i = 0; i < gap; ++i) {
            oscc_controller_->UpdateLossWindow(true);
        }
        oscc_controller_->UpdateLossWindow(false);
        rtp_expect_seq_ = seq + 1;
    }
}

void QoEIntegrationManager::OnPacketLost(uint32_t seq_num) {
    if (UseGccLossProbe()) {
        oscc_controller_->UpdateLossWindow(true);
        NS_LOG_DEBUG("QoEIntegrationManager: Packet " << seq_num << " lost, updated LossWindow");
    }
}

void QoEIntegrationManager::OnTransportFeedback(const std::vector<bool>& packet_received) {
    if (!UseGccLossProbe()) return;
    
    for (bool received : packet_received) {
        oscc_controller_->UpdateLossWindow(!received);
    }
    
    NS_LOG_DEBUG("QoEIntegrationManager: Processed " << packet_received.size() 
                << " feedback entries, current loss rate: " 
                << oscc_controller_->GetCurrentWindowLoss());
}

void QoEIntegrationManager::SimulateLossFromTrace() {
    if (!UseGccLossProbe() || !bw_changer_) return;
    
    double trace_loss = bw_changer_->GetLossAtTime(Simulator::Now().GetMilliSeconds());
    
    static std::default_random_engine generator(std::random_device{}());
    std::uniform_real_distribution<double> distribution(0.0, 1.0);
    
    bool packet_lost = (distribution(generator) < trace_loss);
    oscc_controller_->UpdateLossWindow(packet_lost);
}

void QoEIntegrationManager::AddBandwidthRecord(Time timestamp, double trace_bw, double gcc_bw, double scaled_bw, double mu) {
    Time cleanup_threshold = timestamp - Seconds(60);
    while (!bandwidth_history_.empty() && bandwidth_history_.front().timestamp < cleanup_threshold) {
        bandwidth_history_.pop_front();
    }
    bandwidth_history_.push_back(BandwidthRecord(timestamp, trace_bw, gcc_bw, scaled_bw, mu));

    if (!refreshing_mu_ && gcc_bw > 0.0) {
        MaybeRefreshMu(timestamp, gcc_bw, last_rt_for_mu_);
    }
}

double QoEIntegrationManager::GetNearestGccBandwidth(Time timestamp) const {
    if (bandwidth_history_.empty()) return 0.0;
    
    Time min_diff = Seconds(100);
    double bw = 0;
    for (const auto& r : bandwidth_history_) {
        Time diff = Abs(timestamp - r.timestamp);
        if (diff < min_diff) {
            min_diff = diff;
            bw = r.gcc_bandwidth;
        }
    }
    return bw;
}

double QoEIntegrationManager::GetSmoothedGccBandwidth(Time timestamp, int window_size) const {
    if (bandwidth_history_.empty()) return 0.0;
    
    std::vector<double> recent_bw;
    for (auto it = bandwidth_history_.rbegin(); 
         it != bandwidth_history_.rend() && recent_bw.size() < static_cast<size_t>(window_size); 
         ++it) {
        if (it->gcc_bandwidth > 0) {
            recent_bw.push_back(it->gcc_bandwidth);
        }
    }
    
    if (recent_bw.empty()) return 0.0;
    
    double sum = 0.0;
    for (double bw : recent_bw) {
        sum += bw;
    }
    return sum / recent_bw.size();
}

void QoEIntegrationManager::SetSkipFrameCallback(std::function<void(uint32_t)> callback) {
    skip_callback_ = callback;
}

void QoEIntegrationManager::OutputBandwidthHistory(const std::string& filename) const {
    std::ofstream file(filename);
    if (!file.is_open()) {
        NS_LOG_ERROR("Cannot open bandwidth history file: " << filename);
        return;
    }
    
    file << "timestamp,trace_bandwidth,gcc_bandwidth,scaled_bandwidth,mu" << std::endl;
    for (const auto& record : bandwidth_history_) {
        file << record.timestamp.GetSeconds() << ","
             << record.trace_bandwidth << ","
             << record.gcc_bandwidth << ","
             << record.scaled_bandwidth << ","
             << record.mu_value << std::endl;
    }
    
    file.close();
    NS_LOG_INFO("Bandwidth history saved to: " << filename);
}

} // namespace oscc
