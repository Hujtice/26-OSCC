#ifndef QOE_MANAGER_H
#define QOE_MANAGER_H

#include <unistd.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <deque>
#include <functional>
#include <random>

#include "common_types.h"
#include "mu_learner.h"
#include "oscc_controller.h"
#include "rl_state_manager.h"
#include "network_components.h"
#include "ns3/webrtc-defines.h"
#include "ns3/ex-webrtc-module.h"
#include "ns3/frame-playout-manager.h"

namespace oscc {

using namespace ns3;

class QoEIntegrationManager {
public:
    struct BandwidthRecord {
        Time timestamp;
        double trace_bandwidth;
        double gcc_bandwidth;
        double scaled_bandwidth;
        double mu_value;
        double mu_up;
        double mu_down;

        BandwidthRecord(Time ts, double trace_bw, double gcc_bw, double scaled_bw,
                        double mu, double up = 1.0, double down = 1.0)
            : timestamp(ts), trace_bandwidth(trace_bw), gcc_bandwidth(gcc_bw),
              scaled_bandwidth(scaled_bw), mu_value(mu), mu_up(up), mu_down(down) {}
    };

    QoEIntegrationManager();

    void SetOSCCController(OSCCController* controller);
    OSCCController* GetOSCCController() { return oscc_controller_; }
    void SetRLStateManager(RLStateManager* manager);
    void SetBandwidthChanger(BandwidthChanger* changer);
    void SetWebrtcSender(Ptr<WebrtcSender> sender);

    void SetMuLearner(IMuLearner* learner, bool use_learner = true);
    IMuLearner* GetMuLearner() { return mu_learner_; }
    bool IsLearnerEnabled() const { return use_learner_ && mu_learner_ != nullptr; }
    void SetUseLearner(bool use) { use_learner_ = use && (mu_learner_ != nullptr); }

    void OnPacketReceived(const FramePacketInfo& info, const FrameStatistics& frame_stats);
    void OnFrameComplete(const FrameStatistics& stats);

    void OnRtpSeqReceived(uint32_t seq);
    void OnPacketLost(uint32_t seq_num);
    void OnTransportFeedback(const std::vector<bool>& packet_received);
    void SimulateLossFromTrace();

    void AddBandwidthRecord(Time timestamp, double trace_bw, double gcc_bw, double scaled_bw, double mu);
    const std::deque<BandwidthRecord>& GetBandwidthHistory() const { return bandwidth_history_; }
    double GetNearestGccBandwidth(Time timestamp) const;
    double GetSmoothedGccBandwidth(Time timestamp, int window_size = 5) const;

    void SetSkipFrameCallback(std::function<void(uint32_t)> callback);
    void SetVideoTraceManager(void* unused) {}
    void SetFrameAwareWebrtcTrace(void* unused) {}

    void OutputBandwidthHistory(const std::string& filename) const;
    void OutputFrameQoE(const std::string& filename) const;

    void ApplyMuGainToSender(const MuGainPair& gain, uint32_t gcc_bw_bps,
                             double trace_bw_bps, double bw_util,
                             double t_remain_s = -1.0, double frame_budget_s = -1.0,
                             uint32_t frame_bytes_remaining = 0);
    void ApplyMuToSender(double mu);

    bool UseGccLossProbe() const;
    void SetGainShapingEnabled(bool enabled) { gain_shaping_enabled_ = enabled; }

private:
    MuFeedbackContext BuildMuFeedbackContext(Time now, double gcc_bw, double delay_ms) const;
    double ComputeGccTrend() const;
    double ComputeGccPeakRatio(double current_gcc_bps, Time now) const;
    void UpdateDelayEma(double delay_ms);
    void ResolveLossForMuLookup(double& window_loss, double& burst_loss) const;
    void ApplyPerPacketGainShaping(Time now, double gcc_bw, uint32_t Rt, double bw_util,
                                   double t_remain_s, double frame_budget_s, double delay_ms,
                                   double link_trace_bw, uint32_t frame_bytes_remaining);

private:
    struct FrameQoEDetail {
        uint32_t frame_id;
        double bandwidth_utilization;
        double loss_rate;
        double delay_metric;
        double delay_avg;
        double ddl_miss_rate;
        double qoe_recv;
        double qoe_delay;
        double qoe_loss;
        double qoe_ddl;
        double qoe;
        double mu;
        Time timestamp;
    };

    OSCCController* oscc_controller_;
    RLStateManager* rl_manager_;
    BandwidthChanger* bw_changer_;
    Ptr<WebrtcSender> webrtc_sender_;
    std::deque<BandwidthRecord> bandwidth_history_;
    std::function<void(uint32_t)> skip_callback_;

    IMuLearner* mu_learner_;
    bool use_learner_;
    bool gain_shaping_enabled_;
    double ema_recv_rate_bps_ = 0.0;
    double ema_alpha_ = 0.2;
    double ema_delay_ms_ = 0.0;
    double delay_ema_alpha_ = 0.15;
    uint32_t rtp_expect_seq_ = 1;
    uint32_t last_rt_for_mu_ = 1;
    MuGainPair last_applied_gain_;
    Time last_gain_apply_time_ = Seconds(0);
};

} // namespace oscc

#endif // QOE_MANAGER_H
