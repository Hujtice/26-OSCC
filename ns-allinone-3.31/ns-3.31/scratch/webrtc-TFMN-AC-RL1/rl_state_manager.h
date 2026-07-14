#ifndef RL_STATE_MANAGER_H
#define RL_STATE_MANAGER_H

#include "common_types.h"
#include "mu_gain.h"
#include "mu_learner.h"
#include "oscc_controller.h"
#include <fstream>
#include <functional>
#include <set>
#include <unordered_map>

namespace oscc {

using namespace ns3;

// ============================================================================
// 强化学习状态管理器类
// ============================================================================
class RLStateManager {
public:
    RLStateManager();
    
    // 设置参数
    void SetParameters(double initial_mu, double lmax, Time rtt);
    
    // 计算传输机会 Rt
    uint32_t CalculateTransmissionOpportunities(Time current_time, Time frame_deadline, 
                                               uint32_t packet_size, double trace_bandwidth_bps);
    
    // 计算奖励；可选输出分量供日志/调试
    double CalculateReward(double mu_prev, double recv_rate_bps, double trace_bandwidth_bps,
                          double current_delay_ms, double current_loss_rate, 
                          double miss_deadline_time, uint32_t Rt_current, uint32_t Rt_prev,
                          uint32_t frame_id, uint32_t packet_index,
                          double* out_p_delay = nullptr, double* out_p_loss = nullptr,
                          double* out_p_mddl = nullptr);
    
    // 记录包状态
    void RecordPacketState(uint32_t frame_id, uint32_t packet_index, double mu_used,
                          uint32_t Rt, double loss_rate, double reward,
                          Time send_time, Time recivied_time, Time deadline,
                          double bandwidth_utilization, double p_delay, 
                          double p_loss, double p_mddl, double current_delay_ms);
    void AddFrameTerminalReward(uint32_t frame_id, double terminal_reward);
    
    // Rt分组管理
    void AddPacketToRtGroup(uint32_t frame_id, uint32_t packet_index, uint32_t Rt, 
                           double loss_rate, double reward, Time send_time, double mu_used);
    void FinalizeCurrentRtGroup();
    const std::vector<RtGroupRewardRecord>& GetRtGroupRecords() const { return rt_group_records_; }
    
    // 输出记录到文件
    void OutputStateRecords(const std::string& filename_prefix, double initial_mu, double initial_loss_rate);
    void OutputRtGroupRewards(const std::string& filename_prefix, double initial_mu, double initial_loss_rate);
    void OutputLearnerLog(const std::string& filename_prefix, double initial_mu, double initial_loss_rate);
    
    // Mu值管理
    void SetCurrentMu(double mu);
    double GetCurrentMu() const { return current_mu_; }
    void SetMu(double mu);
    
    // 包记录访问
    const std::vector<PacketStateRecord>& GetPacketRecords() const { return packet_records_; }
    
    // 网络状态更新
    void UpdateNetworkState(double delay_ms, double loss_rate, Time rtt);
    
    // 获取状态
    uint32_t GetLastPacketRt() const { return last_packet_Rt_; }
    void SetCurrentLossRate(double loss_rate);
    double GetCurrentLossRate() const { return current_loss_rate_; }
    double GetMaxLossRate() const { return max_loss_rate_; }
    double GetCurrentDelay() const { return current_delay_; }
    Time GetCurrentRTT() const { return current_rtt_; }
    
    // OSCC集成
    void SetOSCCController(OSCCController* controller);
    bool IsOSCCEnabled() const;
    OSCCController* GetOSCCController() { return oscc_controller_; }
    double GetAdaptiveMu(uint32_t frame_id, uint32_t Rt);
    void NotifyRtGroupComplete(uint32_t frame_id, uint32_t Rt, double loss);
    
    // MuLearner集成
    void SetMuLearner(IMuLearner* learner, bool enable_updates = true);
    bool IsLearnerEnabled() const;
    bool IsLearnerUpdateEnabled() const { return learner_update_enabled_; }
    IMuLearner* GetMuLearner() { return mu_learner_; }
    // gcc_bw_bps / link_trace_bw_bps 兼容旧接口；优先使用 MuFeedbackContext
    double GetLearnerMu(uint32_t Rt, double loss_rate,
                        double gcc_bw_bps = 0.0, double link_trace_bw_bps = 0.0);
    double GetLearnerMu(uint32_t Rt, const MuFeedbackContext& feedback);
    MuGainPair ComputeMuGain(uint32_t Rt, const MuFeedbackContext& feedback);
    const MuGainPair& GetCurrentMuGain() const { return current_gain_; }
    std::string GetLearnerStatus() const;
    // 配置：帧终局奖励权重（可在运行前调整）
    void SetFrameTerminalWeight(double w) { frame_terminal_weight_ = w; }
    double GetFrameTerminalWeight() const { return frame_terminal_weight_; }
    void SetGroupLossPenaltyWeight(double w) { group_loss_penalty_weight_ = w; }
    double GetGroupLossPenaltyWeight() const { return group_loss_penalty_weight_; }

    void SetMuFeedbackPolicy(const MuFeedbackPolicyConfig& config);
    const MuFeedbackPolicyConfig& GetMuFeedbackPolicy() const { return mu_feedback_policy_; }
    void SetMuGainPolicy(const MuGainPolicyConfig& config);
    const MuGainPolicyConfig& GetMuGainPolicy() const { return mu_gain_policy_; }
    void SetGainShapingEnabled(bool enabled) { gain_shaping_enabled_ = enabled; }
    bool IsGainShapingEnabled() const { return gain_shaping_enabled_; }

    // Route B：每包更新决策上下文；Rt 组边界更新表偏置
    void SetDecisionContext(const MuFeedbackContext& feedback, uint32_t Rt,
                            double t_remain_s, double frame_budget_s = 0.0);
    using MuGainChangeCallback = std::function<void(const MuGainPair&, uint32_t gcc_bw_bps)>;
    void SetMuGainChangeCallback(MuGainChangeCallback cb);
    using MuChangeCallback = std::function<void(double)>;
    void SetMuChangeCallback(MuChangeCallback cb);
    
private:
    struct RtGroup {
        uint32_t frame_id;
        uint32_t Rt_value;
        double loss_rate;
        double max_loss_rate;
        double mu_used;
        double avg_reward;
        uint32_t packet_count;
        double reward_sum;
        double terminal_reward_sum;
        Time start_time;
        Time end_time;
        
        RtGroup() : frame_id(0), Rt_value(0), loss_rate(0.0), max_loss_rate(0.0), mu_used(1.0),
               avg_reward(0.0), packet_count(0), reward_sum(0.0), terminal_reward_sum(0.0),
                   start_time(Seconds(0)), end_time(Seconds(0)) {}
    };

    MuState BuildMuState(uint32_t Rt, const MuFeedbackContext& feedback) const;
    MuState BuildMuStateForRtGroup(uint32_t Rt, double group_loss, double mu_applied) const;
    double ComputeRtGroupAvgReward(const RtGroup& group) const;
    double ComputeRecordAvgReward(double reward_sum, uint32_t packet_count,
                                  double terminal_reward, double max_loss_rate) const;
    void SubmitRtGroupExperience(const RtGroup& group, double avg_reward);
    void TrySubmitRtGroupLearning(uint32_t frame_id, uint32_t rt_value, double loss_rate,
                                  double max_loss_rate, double mu_used, uint32_t packet_count,
                                  double reward_sum, double terminal_reward);
    void DecideMuAtRtGroupEnd();
    void LookupTableBias(uint32_t Rt, const MuFeedbackContext& feedback,
                         double& up_bias, double& down_bias) const;
    MuGainPair ApplyGainSlewRate(const MuGainPair& target);

    double current_mu_;
    MuGainPair current_gain_;
    MuGainPair last_applied_gain_;
    MuGainPolicyConfig mu_gain_policy_;
    bool gain_shaping_enabled_;
    MuGainChangeCallback mu_gain_change_callback_;
    double max_loss_rate_;
    double current_loss_rate_;
    double frame_terminal_weight_;
    double group_loss_penalty_weight_;
    MuFeedbackPolicyConfig mu_feedback_policy_;
    double last_feedback_mu_;
    MuFeedbackContext last_decision_context_;
    double last_t_remain_norm_;
    MuChangeCallback mu_change_callback_;
    uint32_t last_packet_Rt_;
    Time current_rtt_;
    double current_delay_;
    std::vector<PacketStateRecord> packet_records_;
    
    RtGroup current_rt_group_;
    std::vector<RtGroupRewardRecord> rt_group_records_;
    std::unordered_map<uint32_t, double> frame_terminal_rewards_;
    std::set<std::pair<uint32_t, uint32_t>> submitted_experiences_;
    
    // OSCC集成
    OSCCController* oscc_controller_;
    bool oscc_enabled_;
    
    // MuLearner集成
    IMuLearner* mu_learner_;
    bool learner_enabled_;
    bool learner_update_enabled_;
};

} // namespace oscc

#endif // RL_STATE_MANAGER_H