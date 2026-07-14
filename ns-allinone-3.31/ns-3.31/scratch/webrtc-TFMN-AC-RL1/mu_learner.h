#ifndef MU_LEARNER_H
#define MU_LEARNER_H

#include "common_types.h"
#include <map>
#include <random>
#include <sstream>
#include <iomanip>
#include <utility>

namespace oscc {

// 单次 Bandit 策略梯度更新的训练轨迹（用于 loss 收敛曲线）
struct BanditTrainingStep {
    uint32_t update = 0;
    double reward = 0.0;
    double baseline = 0.0;
    double advantage = 0.0;
    double surrogate_loss = 0.0;  // L_t = -A_t * mu_pred
    double abs_advantage = 0.0;
    double mu_pred = 1.0;
    double theta_norm = 0.0;
    double delta_theta_norm = 0.0;  // ||theta_t - theta_{t-1}|| after update
    double delta_mu = 0.0;          // |mu_pred_t - mu_pred_{t-1}|
};

// ============================================================================
// 学习器接口（纯虚类）- 未来可扩展为 Actor-Critic
// ============================================================================
class IMuLearner {
public:
    virtual ~IMuLearner() = default;
    
    // 推理：给定状态输出动作
    virtual MuAction Act(const MuState& state) = 0;
    
    // 接收经验样本（组级）
    virtual void Observe(const MuExperience& exp) = 0;
    
    // 触发更新（可由调度器控制频率）
    virtual void MaybeUpdate() = 0;
    
    // 获取当前 mu 值（用于日志）
    virtual double CurrentMu() const = 0;
    
    // 获取学习器状态用于日志
    virtual std::string GetStatusString() const = 0;
    
    // 获取 theta 的 L2 范数
    virtual double GetThetaNorm() const = 0;
    
    // 获取当前 baseline
    virtual double GetBaseline() const = 0;
};

// ============================================================================
// BanditMuLearner - 轻量确定性策略 + 噪声探索 + 组级梯度更新
// ============================================================================
class BanditMuLearner : public IMuLearner {
public:
    BanditMuLearner(const MuLearnerConfig& config = MuLearnerConfig());
    
    MuAction Act(const MuState& state) override;
    void Observe(const MuExperience& exp) override;
    void MaybeUpdate() override;
    double CurrentMu() const override;
    std::string GetStatusString() const override;
    double GetThetaNorm() const override;
    double GetBaseline() const override;
    
    // End of simulation episode: reset per-episode buffers.
    void EndEpisode();
    
    // 获取配置（用于日志）
    const MuLearnerConfig& GetConfig() const { return config_; }
    
    // 设置探索开关
    void SetExplorationEnabled(bool enabled) {
        config_.exploration_enabled = enabled;
    }
    
    // 获取 theta 向量（用于日志）
    const std::vector<double>& GetTheta() const { return theta_; }
    uint32_t GetUpdateCount() const { return update_count_; }
    const std::string& GetModelPath() const { return model_path_; }
    double GetLastSurrogateLoss() const { return last_surrogate_loss_; }
    const std::vector<BanditTrainingStep>& GetTrainingTrace() const { return training_trace_; }

    bool SaveThetaCsv(const std::string& filename) const;
    bool LoadThetaCsv(const std::string& filename);
    bool OutputTrainingTraceCsv(const std::string& filename) const;
    
private:
    void TouchModelFile();
    double ClipReward(double reward) const;
    double EpisodeMeanReward() const;
    void UpdateRewardStats(double raw_reward);
    double NormalizeAdvantage(double advantage) const;
    void ProcessExperience(const MuExperience& exp, double reward_signal);
    MuLearnerConfig config_;
    std::vector<double> theta_;
    double baseline_;
    double last_mu_;
    MuState last_state_;
    std::vector<double> last_features_;
    double last_sigmoid_;
    uint32_t update_count_;
    std::string model_path_;
    double last_surrogate_loss_ = 0.0;
    double last_logged_mu_pred_ = 0.0;
    bool has_last_logged_mu_pred_ = false;
    std::vector<BanditTrainingStep> training_trace_;
    
    std::vector<double> episode_rewards_;
    double reward_run_mean_ = 0.0;
    double reward_run_var_ = 1.0;
    bool has_reward_stats_ = false;
    
    std::vector<MuExperience> pending_experiences_;
    std::mt19937 rng_;
};

// ============================================================================
// TableMuLearner - (Rt, loss) -> mu 查表；按该格子的 reward 独立更新 mu
// ============================================================================
class TableMuLearner : public IMuLearner {
public:
    static constexpr double kDefaultCellMu = 1.0;
    static constexpr uint32_t kSevereLossBin = 11;

    using TableKey = std::pair<uint32_t, uint32_t>;

    TableMuLearner(const MuLearnerConfig& config = MuLearnerConfig());

    MuAction Act(const MuState& state) override;
    void Observe(const MuExperience& exp) override;
    void MaybeUpdate() override;
    double CurrentMu() const override;
    std::string GetStatusString() const override;
    double GetThetaNorm() const override;
    double GetBaseline() const override;

    const MuLearnerConfig& GetConfig() const { return config_; }
    const std::map<TableKey, MuTableEntry>& GetTable() const { return table_; }
    uint32_t GetTableSize() const { return static_cast<uint32_t>(table_.size()); }
    uint32_t GetUpdateCount() const { return update_count_; }
    const std::string& GetModelPath() const { return model_path_; }

    void SetExplorationEnabled(bool enabled) {
        config_.exploration_enabled = enabled;
    }

    TableKey MakeKey(const MuState& state) const;
    static double LossFromBin(uint32_t loss_bin, double loss_bin_size);
    void OutputTableCsv(const std::string& filename) const;
    bool LoadTableCsv(const std::string& filename);
    bool SaveTableCsv(const std::string& filename) const;
    bool SaveTableMatrixCsv(const std::string& filename) const;

private:
    TableKey ResolveLookupKey(TableKey key) const;
    MuTableEntry& GetOrCreateEntry(const TableKey& key);
    double ClipMu(double mu) const;
    double ClipMuStep(double mu_prev, double mu_new) const;
    double InitialMuForKey(const TableKey& key) const;
    void ApplyLossLevelCaps();
    void EnsureGlobalGrid();
    void ProjectMonotonicTable();
    void TouchModelFile();

    MuLearnerConfig config_;
    std::map<TableKey, MuTableEntry> table_;
    double last_mu_;
    TableKey last_key_;
    bool has_last_key_;
    uint32_t update_count_;
    double global_baseline_;
    std::string model_path_;
    bool matrix_seed_mode_;
    uint32_t max_rt_in_table_;
    std::vector<MuExperience> pending_experiences_;
    std::mt19937 rng_;
};

} // namespace oscc

#endif // MU_LEARNER_H