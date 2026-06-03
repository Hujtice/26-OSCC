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

// ============================================================================
// QoEIntegrationManager - QoE集成管理器
// ============================================================================
class QoEIntegrationManager {
public:
    struct BandwidthRecord {
        Time timestamp;
        double trace_bandwidth;
        double gcc_bandwidth;
        double scaled_bandwidth;
        double mu_value;
        
        BandwidthRecord(Time ts, double trace_bw, double gcc_bw, double scaled_bw, double mu)
            : timestamp(ts), trace_bandwidth(trace_bw), gcc_bandwidth(gcc_bw), 
              scaled_bandwidth(scaled_bw), mu_value(mu) {}
    };

    QoEIntegrationManager();

    // 设置各个组件
    void SetOSCCController(OSCCController* controller);
    OSCCController* GetOSCCController() { return oscc_controller_; }
    void SetRLStateManager(RLStateManager* manager);
    void SetBandwidthChanger(BandwidthChanger* changer);
    void SetWebrtcSender(Ptr<WebrtcSender> sender);
    
    // MuLearner集成
    void SetMuLearner(IMuLearner* learner, bool use_learner = true);
    IMuLearner* GetMuLearner() { return mu_learner_; }
    bool IsLearnerEnabled() const { return use_learner_ && mu_learner_ != nullptr; }
    void SetUseLearner(bool use) { use_learner_ = use && (mu_learner_ != nullptr); }
    
    // 回调处理
    void OnPacketReceived(const FramePacketInfo& info, const FrameStatistics& frame_stats);
    void OnFrameComplete(const FrameStatistics& stats);
    
    // RTCP / RTP 收包反馈（用于 GCC 滑动窗口丢包率）
    void OnRtpSeqReceived(uint32_t seq);
    void OnPacketLost(uint32_t seq_num);
    void OnTransportFeedback(const std::vector<bool>& packet_received);
    void SimulateLossFromTrace();
    
    // 带宽历史管理
    void AddBandwidthRecord(Time timestamp, double trace_bw, double gcc_bw, double scaled_bw, double mu);
    const std::deque<BandwidthRecord>& GetBandwidthHistory() const { return bandwidth_history_; }
    double GetNearestGccBandwidth(Time timestamp) const;
    double GetSmoothedGccBandwidth(Time timestamp, int window_size = 5) const;
    
    // 跳帧回调
    void SetSkipFrameCallback(std::function<void(uint32_t)> callback);
    
    // 兼容性接口
    void SetVideoTraceManager(void* unused) {}
    void SetFrameAwareWebrtcTrace(void* unused) {}
    
    // 输出带宽历史到文件
    void OutputBandwidthHistory(const std::string& filename) const;
    // 输出帧级 QoE 到文件（兼容 OSCC 输出）
    void OutputFrameQoE(const std::string& filename) const;

    void ApplyMuToSender(double mu);

    bool UseGccLossProbe() const;

private:
    MuFeedbackContext BuildMuFeedbackContext(Time now, double gcc_bw, double delay_ms) const;
    double ComputeGccTrend() const;
    void UpdateDelayEma(double delay_ms);
    void ResolveLossForMuLookup(double& window_loss, double& burst_loss) const;
    void MaybeRefreshMu(Time now, double gcc_bw, uint32_t Rt);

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

private:
    OSCCController* oscc_controller_;
    RLStateManager* rl_manager_;
    BandwidthChanger* bw_changer_;
    Ptr<WebrtcSender> webrtc_sender_;
    std::deque<BandwidthRecord> bandwidth_history_;
    std::function<void(uint32_t)> skip_callback_;
    
    // MuLearner
    IMuLearner* mu_learner_;
    bool use_learner_;
    // EMA 平滑的接收速率（bps）及平滑因子（alpha）
    double ema_recv_rate_bps_ = 0.0;
    double ema_alpha_ = 0.2; // 默认平滑系数，越大响应越快，越小越平滑
    double ema_delay_ms_ = 0.0;
    double delay_ema_alpha_ = 0.15;
    uint32_t rtp_expect_seq_ = 1;  // 与 WebrtcTrace 序号空洞统计一致
    uint32_t last_rt_for_mu_ = 1;
    bool refreshing_mu_ = false;
};

} // namespace oscc

#endif // QOE_MANAGER_H
