#include "mu_learner.h"
#include "ns3/log.h"
#include <fstream>
#include <cmath>
#include <algorithm>
#include <limits>
#include <sstream>
#include <sys/stat.h>
#include <cerrno>

namespace oscc {

constexpr uint32_t TableMuLearner::kSevereLossBin;

NS_LOG_COMPONENT_DEFINE("MuLearner");

namespace {
MuTableEntry InitialEntryForKey(const TableMuLearner::TableKey& key, const MuLearnerConfig& config);
double ClipBias(double v, double lo, double hi);
}

// ============================================================================
// TableMuLearner
// ============================================================================

TableMuLearner::TableMuLearner(const MuLearnerConfig& config)
    : config_(config), last_mu_(kDefaultCellMu), has_last_key_(false),
      update_count_(0), global_baseline_(0.0), model_path_(config.table_model_path),
      matrix_seed_mode_(false), max_rt_in_table_(static_cast<uint32_t>(std::round(config.rt_max))) {
    config_.initial_mu = kDefaultCellMu;
    if (!model_path_.empty()) {
        matrix_seed_mode_ = LoadTableCsv(model_path_);
    }
    if (!matrix_seed_mode_) {
        EnsureGlobalGrid();
        for (auto& pair : table_) {
            pair.second = InitialEntryForKey(pair.first, config_);
        }
        ProjectMonotonicTable();
        if (config_.table_persistent && !model_path_.empty()) {
            SaveTableCsv(model_path_);
        }
    } else {
        max_rt_in_table_ = 0;
        for (const auto& pair : table_) {
            max_rt_in_table_ = std::max(max_rt_in_table_, pair.first.first);
        }
        if (config_.table_enforce_monotonic) {
            ProjectMonotonicTable();
        }
    }

    if (config_.rng_seed >= 0) {
        rng_.seed(static_cast<uint32_t>(config_.rng_seed & 0xffffffffu));
    } else {
        std::random_device rd;
        rng_.seed(rd());
    }

    std::cout << "=== TableMuLearner Initialized (Rt,loss)->gain bias) ===" << std::endl;
    std::cout << "  rng_seed: " << (config_.rng_seed >= 0 ? std::to_string(config_.rng_seed)
                                                          : std::string("random_device"))
              << std::endl;
    std::cout << "  mu_range: [" << config_.mu_min << ", " << config_.mu_max << "]" << std::endl;
    std::cout << "  initial_mu (new cells): semantic by (Rt,loss_bin)" << std::endl;
    std::cout << "  loss bins: 0:[0,1%), 1:[1%,2%), ..., 10:[10%,11%), 11:[11%,20%]" << std::endl;
    std::cout << "  baseline_decay: " << config_.baseline_decay << std::endl;
    std::cout << "  exploration_sigma: " << config_.exploration_sigma
              << (config_.exploration_enabled ? " (on)" : " (off)") << std::endl;
    std::cout << "  monotonic_table: " << (config_.table_enforce_monotonic ? "enabled" : "disabled") << std::endl;
    std::cout << "  table_update: " << (config_.table_update_enabled ? "enabled" : "lookup-only") << std::endl;
    std::cout << "  model_path: " << (model_path_.empty() ? "<none>" : model_path_) << std::endl;
    std::cout << "=======================================================" << std::endl;
}

namespace {
std::string TrimCopy(const std::string& s) {
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return "";
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

double NormalizeLossToRatio(double loss) {
    if (loss < 0.0) {
        return 0.0;
    }
    if (loss > 1.0) {
        loss /= 100.0;
    }
    return std::min(loss, 1.0);
}

uint32_t ToSemanticLossBin(double loss_ratio) {
    // Use 1% granularity bins: 0 -> [0,1%), 1 -> [1%,2%), ... 10 -> [10%,11%), 11 -> [11%,20%]
    if (loss_ratio < 0.0) return 0;
    uint32_t bin = static_cast<uint32_t>(std::floor(loss_ratio * 100.0));
    if (bin >= TableMuLearner::kSevereLossBin) return TableMuLearner::kSevereLossBin;
    return bin;
}

double SemanticBinRepresentativeLoss(uint32_t loss_bin) {
    if (loss_bin >= TableMuLearner::kSevereLossBin) {
        return 0.155;
    }
    return 0.005 + 0.01 * static_cast<double>(loss_bin);
}

double ClipBias(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

MuTableEntry InitialEntryForKey(const TableMuLearner::TableKey& key,
                              const MuLearnerConfig& config) {
    const double rt_den = std::max(1.0, config.rt_max);
    const double rt_norm = std::min(static_cast<double>(key.first) / rt_den, 1.0);
    const double urgency = 1.0 - rt_norm;
    const uint32_t loss_bin = key.second;
    MuTableEntry entry;

    if (loss_bin >= TableMuLearner::kSevereLossBin) {
        entry.mu_up_bias = -0.08;
        entry.mu_down_bias = 0.0;
        return entry;
    }

    const double loss_sev = std::min(static_cast<double>(loss_bin) / 6.0, 1.0);
    entry.mu_up_bias = ClipBias(0.06 * rt_norm - 0.05 * loss_sev, -0.1, 0.15);
    entry.mu_down_bias = ClipBias(0.10 * urgency * (1.0 - loss_sev), 0.0, 0.25);
    if (key.first <= 1 && loss_bin <= 2) {
        entry.mu_down_bias = std::max(entry.mu_down_bias, 0.12);
        entry.mu_up_bias = std::min(entry.mu_up_bias, 0.04);
    }
    return entry;
}
}

TableMuLearner::TableKey TableMuLearner::MakeKey(const MuState& state) const {
    uint32_t rt_key = static_cast<uint32_t>(std::max(0.0, std::round(state.rt)));
    const double loss_ratio = NormalizeLossToRatio(state.EffectiveLoss());
    uint32_t loss_bin = ToSemanticLossBin(loss_ratio);
    return TableKey(rt_key, loss_bin);
}

double TableMuLearner::LossFromBin(uint32_t loss_bin, double loss_bin_size) {
    (void)loss_bin_size;
    return SemanticBinRepresentativeLoss(loss_bin);
}

TableMuLearner::TableKey TableMuLearner::ResolveLookupKey(TableKey key) const {
    if (matrix_seed_mode_ && key.first > max_rt_in_table_) {
        key.first = max_rt_in_table_;
    }
    return key;
}

MuTableEntry& TableMuLearner::GetOrCreateEntry(const TableKey& key) {
    const TableKey lookup_key = ResolveLookupKey(key);
    auto it = table_.find(lookup_key);
    if (it != table_.end()) {
        return it->second;
    }

    if (matrix_seed_mode_) {
        const TableKey severe_key(lookup_key.first, kSevereLossBin);
        it = table_.find(severe_key);
        if (it != table_.end()) {
            return it->second;
        }
        static MuTableEntry fallback_entry;
        return fallback_entry;
    }

    const MuTableEntry init_entry = InitialEntryForKey(lookup_key, config_);
    it = table_.emplace(lookup_key, init_entry).first;
    std::cout << "[TableMuLearner] New cell Rt=" << lookup_key.first
              << ", loss_bin=" << lookup_key.second
              << " (loss≈" << LossFromBin(lookup_key.second, config_.loss_bin_size) << ")"
              << " -> up_bias=" << init_entry.mu_up_bias
              << " down_bias=" << init_entry.mu_down_bias << std::endl;
    return it->second;
}

double TableMuLearner::ClipMu(double mu) const {
    return std::max(config_.mu_min, std::min(config_.mu_max, mu));
}

double TableMuLearner::ClipMuStep(double mu_prev, double mu_new) const {
    const double lo = mu_prev - config_.mu_step_max;
    const double hi = mu_prev + config_.mu_step_max;
    return ClipMu(std::max(lo, std::min(hi, mu_new)));
}

double TableMuLearner::InitialMuForKey(const TableKey& key) const {
    return InitialEntryForKey(key, config_).mu_up_bias;
}

MuAction TableMuLearner::Act(const MuState& state) {
    TableKey key = MakeKey(state);
    MuTableEntry& entry = GetOrCreateEntry(key);
    double mu_up = 1.0 + entry.mu_up_bias;
    double mu_down = std::max(0.45, 1.0 - entry.mu_down_bias);
    // Exploration only shapes the executed action; table cells update from Observe().
    if (config_.exploration_enabled && config_.exploration_sigma > 0.0) {
        std::normal_distribution<double> noise(0.0, config_.exploration_sigma);
        mu_up += noise(rng_);
        mu_down += 0.5 * noise(rng_);
    }
    mu_up = ClipMu(mu_up);
    mu_down = std::max(config_.mu_min, std::min(1.0, mu_down));
    last_mu_ = 0.5 * (mu_up + mu_down);
    last_key_ = key;
    has_last_key_ = true;

    NS_LOG_DEBUG("TableMuLearner::Act Rt=" << key.first << ", loss_bin=" << key.second
                << " up_bias=" << entry.mu_up_bias << " down_bias=" << entry.mu_down_bias);
    return MuAction(mu_up, mu_down, 0.0);
}

void TableMuLearner::Observe(const MuExperience& exp) {
    pending_experiences_.push_back(exp);
}

void TableMuLearner::MaybeUpdate() {
    if (pending_experiences_.empty()) {
        return;
    }

    if (!config_.table_update_enabled) {
        pending_experiences_.clear();
        return;
    }

    for (const auto& exp : pending_experiences_) {
        const TableKey key = MakeKey(exp.state);
        MuTableEntry& entry = GetOrCreateEntry(key);
        entry.baseline_reward = config_.baseline_decay * entry.baseline_reward
                              + (1.0 - config_.baseline_decay) * exp.reward;
        const double advantage = exp.reward - entry.baseline_reward;
        const double up_prev = entry.mu_up_bias;
        const double down_prev = entry.mu_down_bias;
        double up_step = config_.learning_rate * advantage * 0.4;
        double down_step = config_.learning_rate * advantage * 0.25;
        if (exp.state.rt >= 5.0) {
            down_step += config_.learning_rate * advantage * 0.15;
            if (advantage < 0.0) {
                up_step += config_.learning_rate * advantage * 0.20;
            }
        }
        if (exp.state.t_remain_norm < 0.65 && exp.state.EffectiveLoss() < 0.04) {
            down_step += config_.learning_rate * advantage * 0.2;
        }
        entry.mu_up_bias = ClipBias(up_prev + up_step, -0.12, 0.18);
        entry.mu_down_bias = ClipBias(down_prev + down_step, 0.0, 0.30);
        if (advantage < 0.0) {
            entry.mu_up_bias = std::min(entry.mu_up_bias, up_prev - config_.learning_rate * 0.02);
            if (exp.state.EffectiveLoss() >= 0.04) {
                entry.mu_down_bias = std::max(entry.mu_down_bias, down_prev + config_.learning_rate * 0.02);
            }
        }
        entry.last_reward = exp.reward;
        entry.visit_count++;
        last_mu_ = 1.0 + entry.mu_up_bias;
        last_key_ = key;
        has_last_key_ = true;
        update_count_++;
    }
    pending_experiences_.clear();

    if (config_.table_enforce_monotonic) {
        ProjectMonotonicTable();
    }
    // Do NOT decay exploration_sigma here: MaybeUpdate runs once per Rt-group
    // (~10k/episode). Episode-level decay is applied by the training driver via env.
    TouchModelFile();
}

double TableMuLearner::CurrentMu() const {
    return last_mu_;
}

std::string TableMuLearner::GetStatusString() const {
    std::ostringstream oss;
    oss << "table_cells=" << table_.size()
        << ", updates=" << update_count_
        << ", global_baseline=" << std::fixed << std::setprecision(4) << global_baseline_
        << ", monotonic=" << (config_.table_enforce_monotonic ? "yes" : "no");
    if (has_last_key_) {
        oss << ", last_key=(Rt=" << last_key_.first << ",loss_bin=" << last_key_.second << ")"
            << ", last_mu=" << last_mu_;
    }
    if (!model_path_.empty()) {
        oss << ", model_path=" << model_path_;
    }
    return oss.str();
}

double TableMuLearner::GetThetaNorm() const {
    return static_cast<double>(table_.size());
}

double TableMuLearner::GetBaseline() const {
    return global_baseline_;
}

void TableMuLearner::OutputTableCsv(const std::string& filename) const {
    if (matrix_seed_mode_) {
        SaveTableMatrixCsv(filename);
    } else {
        SaveTableCsv(filename);
    }
}

bool TableMuLearner::LoadTableCsv(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        return false;
    }

    std::string line;
    bool matrix_format = false;
    std::vector<uint32_t> matrix_loss_bins;
    while (std::getline(file, line)) {
        line = TrimCopy(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (line.rfind("Rt,", 0) == 0) {
            std::stringstream header_ss(line);
            std::string item;
            std::vector<std::string> header_cols;
            while (std::getline(header_ss, item, ',')) {
                header_cols.push_back(TrimCopy(item));
            }
            if (!header_cols.empty()) {
                matrix_format = false;
                matrix_loss_bins.clear();
                for (size_t i = 1; i < header_cols.size(); ++i) {
                    const std::string& col = header_cols[i];
                    if (col.find('%') != std::string::npos || col.find('~') != std::string::npos) {
                        matrix_format = true;
                        if (col.find("11") != std::string::npos || col.find("20") != std::string::npos) {
                            matrix_loss_bins.push_back(kSevereLossBin);
                        } else {
                            uint32_t bin = static_cast<uint32_t>(std::stoul(col));
                            matrix_loss_bins.push_back(std::min<uint32_t>(bin, kSevereLossBin));
                        }
                    }
                }
            }
            continue;
        }

        std::stringstream ss(line);
        std::string item;
        std::vector<std::string> cols;
        while (std::getline(ss, item, ',')) {
            cols.push_back(TrimCopy(item));
        }

        try {
            if (matrix_format) {
                if (cols.size() < 2 || matrix_loss_bins.empty()) {
                    continue;
                }
                const uint32_t rt = static_cast<uint32_t>(std::stoul(cols[0]));
                const size_t value_count = std::min(cols.size() - 1, matrix_loss_bins.size());
                for (size_t i = 0; i < value_count; ++i) {
                    const double legacy_mu = std::stod(cols[i + 1]);
                    const TableKey key(rt, matrix_loss_bins[i]);
                    MuTableEntry entry = InitialEntryForKey(key, config_);
                    entry.mu_up_bias = ClipBias(legacy_mu - 1.0, -0.12, 0.18);
                    entry.baseline_reward = 0.0;
                    entry.last_reward = 0.0;
                    entry.visit_count = 0;
                    table_[key] = entry;
                }
            } else {
                if (cols.size() < 7) {
                    continue;
                }
                const uint32_t rt = static_cast<uint32_t>(std::stoul(cols[0]));
                uint32_t loss_bin = static_cast<uint32_t>(std::stoul(cols[1]));
                if (loss_bin > kSevereLossBin) {
                    loss_bin = kSevereLossBin;
                }
                TableKey key(rt, loss_bin);
                MuTableEntry entry = InitialEntryForKey(key, config_);
                const double legacy_mu = std::stod(cols[3]);
                entry.mu_up_bias = ClipBias(legacy_mu - 1.0, -0.12, 0.18);
                if (cols.size() >= 8) {
                    entry.mu_down_bias = ClipBias(std::stod(cols[4]), 0.0, 0.30);
                    entry.baseline_reward = std::stod(cols[5]);
                    entry.last_reward = std::stod(cols[6]);
                    entry.visit_count = static_cast<uint32_t>(std::stoul(cols[7]));
                } else {
                    entry.baseline_reward = std::stod(cols[4]);
                    entry.last_reward = std::stod(cols[5]);
                    entry.visit_count = static_cast<uint32_t>(std::stoul(cols[6]));
                }

                auto it = table_.find(key);
                if (it == table_.end()) {
                    table_[key] = entry;
                } else {
                    it->second.mu_up_bias = std::min(it->second.mu_up_bias, entry.mu_up_bias);
                    it->second.mu_down_bias = std::max(it->second.mu_down_bias, entry.mu_down_bias);
                    it->second.last_reward = entry.last_reward;
                    it->second.baseline_reward = (it->second.baseline_reward + entry.baseline_reward) * 0.5;
                    it->second.visit_count += entry.visit_count;
                }
            }
        } catch (...) {
            continue;
        }
    }

    if (matrix_format || filename.find("global_rt_loss_mu_matrix") != std::string::npos) {
        matrix_seed_mode_ = !table_.empty();
    }

    std::cout << "[TableMuLearner] Loaded model from " << filename
              << " with " << table_.size() << " cells"
              << (matrix_seed_mode_ ? " (matrix seed)" : "") << std::endl;
    if (config_.table_enforce_monotonic && !table_.empty()) {
        ProjectMonotonicTable();
        if (config_.table_persistent && !model_path_.empty()) {
            SaveTableCsv(model_path_);
        }
    }
    return !table_.empty();
}

bool TableMuLearner::SaveTableMatrixCsv(const std::string& filename) const {
    std::ofstream file(filename);
    if (!file.is_open()) {
        NS_LOG_ERROR("Cannot open mu matrix file: " << filename);
        return false;
    }

    file << "# Rt-loss -> mu_up bias matrix (legacy col = 1+up_bias)" << std::endl;
    file << "# loss_bin: 0:[0,1%), 1:[1%,2%), ..., 10:[10%,11%), 11:[11%,20%]" << std::endl;
    file << "Rt,0%,1%,2%,3%,4%,5%,6%,7%,8%,9%,10%,11%~20%" << std::endl;

    const uint32_t max_rt = std::max(max_rt_in_table_, static_cast<uint32_t>(1));
    for (uint32_t rt = 0; rt <= max_rt; ++rt) {
        file << rt;
        for (uint32_t loss_bin = 0; loss_bin <= kSevereLossBin; ++loss_bin) {
            const TableKey key(rt, loss_bin);
            auto it = table_.find(key);
            const double legacy_mu =
                (it != table_.end()) ? (1.0 + it->second.mu_up_bias) : 1.0;
            file << "," << legacy_mu;
        }
        file << std::endl;
    }

    file.close();
    std::cout << "[TableMuLearner] Saved matrix (" << (max_rt + 1) << "x"
              << (kSevereLossBin + 1) << ") to " << filename << std::endl;
    return true;
}

bool TableMuLearner::SaveTableCsv(const std::string& filename) const {
    if (matrix_seed_mode_) {
        return SaveTableMatrixCsv(filename);
    }

    std::ofstream file(filename);
    if (!file.is_open()) {
        NS_LOG_ERROR("Cannot open mu table file: " << filename);
        return false;
    }

    file << "# Mu gain bias table: (Rt, loss_bin) -> up/down bias" << std::endl;
    file << "# Rt up -> larger up_bias; Rt down -> larger down_bias; loss up -> smaller up_bias"
         << std::endl;
    file << "Rt,loss_bin,loss_approx,mu_up_bias,mu_down_bias,baseline_reward,last_reward,visit_count"
         << std::endl;

    for (const auto& pair : table_) {
        const TableKey& key = pair.first;
        const MuTableEntry& entry = pair.second;
        file << key.first << ","
             << key.second << ","
             << LossFromBin(key.second, config_.loss_bin_size) << ","
             << entry.mu_up_bias << ","
             << entry.mu_down_bias << ","
             << entry.baseline_reward << ","
             << entry.last_reward << ","
             << entry.visit_count << std::endl;
    }

    file.close();
    if (config_.table_persistent) {
        std::cout << "[TableMuLearner] Saved " << table_.size()
                  << " cells to " << filename << std::endl;
    }
    return true;
}

void TableMuLearner::EnsureGlobalGrid() {
    const uint32_t max_rt = std::max<uint32_t>(1, static_cast<uint32_t>(std::round(config_.rt_max)));
    const uint32_t max_loss_bin = kSevereLossBin; // 0..10 => 0%-10%, 11 => 11%-20%

    for (uint32_t rt = 0; rt <= max_rt; ++rt) {
        for (uint32_t loss_bin = 0; loss_bin <= max_loss_bin; ++loss_bin) {
            GetOrCreateEntry(TableKey(rt, loss_bin));
        }
    }
}

void TableMuLearner::ApplyLossLevelCaps() {
    for (auto& pair : table_) {
        const uint32_t loss_bin = pair.first.second;
        MuTableEntry& entry = pair.second;
        if (loss_bin >= kSevereLossBin) {
            entry.mu_up_bias = std::min(entry.mu_up_bias, -0.02);
        } else if (loss_bin >= 6) {
            entry.mu_up_bias = std::min(entry.mu_up_bias, 0.04);
        } else if (loss_bin <= 2) {
            entry.mu_up_bias = ClipBias(entry.mu_up_bias, -0.05, 0.18);
        }
        entry.mu_down_bias = ClipBias(entry.mu_down_bias, 0.0, 0.30);
    }
}

void TableMuLearner::ProjectMonotonicTable() {
    if (table_.empty()) {
        return;
    }

    ApplyLossLevelCaps();

    if (!config_.table_enforce_monotonic) {
        return;
    }

    std::vector<uint32_t> rts;
    std::vector<uint32_t> loss_bins;
    for (const auto& pair : table_) {
        rts.push_back(pair.first.first);
        loss_bins.push_back(pair.first.second);
    }
    std::sort(rts.begin(), rts.end());
    rts.erase(std::unique(rts.begin(), rts.end()), rts.end());
    std::sort(loss_bins.begin(), loss_bins.end());
    loss_bins.erase(std::unique(loss_bins.begin(), loss_bins.end()), loss_bins.end());

    for (int iter = 0; iter < 4; ++iter) {
        for (const auto& loss_bin : loss_bins) {
            double prev_up = -0.12;
            for (const auto& rt : rts) {
                MuTableEntry& entry = GetOrCreateEntry(TableKey(rt, loss_bin));
                entry.mu_up_bias = std::max(entry.mu_up_bias, prev_up);
                prev_up = entry.mu_up_bias;
            }
        }

        for (const auto& loss_bin : loss_bins) {
            double prev_down = 0.0;
            for (auto rit = rts.rbegin(); rit != rts.rend(); ++rit) {
                MuTableEntry& entry = GetOrCreateEntry(TableKey(*rit, loss_bin));
                entry.mu_down_bias = std::max(entry.mu_down_bias, prev_down);
                prev_down = entry.mu_down_bias;
            }
        }

        for (const auto& rt : rts) {
            double prev_up = 0.18;
            for (auto lit = loss_bins.rbegin(); lit != loss_bins.rend(); ++lit) {
                MuTableEntry& entry = GetOrCreateEntry(TableKey(rt, *lit));
                entry.mu_up_bias = std::min(entry.mu_up_bias, prev_up);
                prev_up = entry.mu_up_bias;
            }
        }
    }

    ApplyLossLevelCaps();
}

void TableMuLearner::TouchModelFile() {
    if (!config_.table_update_enabled || !config_.table_persistent || model_path_.empty()) {
        return;
    }
    SaveTableCsv(model_path_);
}

namespace {
constexpr size_t kBanditFeatureDim = 7;

std::vector<double> MuStateFeatures(const MuState& state, const MuLearnerConfig& config) {
    return {
        std::min(state.rt / config.rt_max, 1.0),
        std::min(state.EffectiveLoss() / config.loss_max, 1.0),
        std::min(state.burst_loss / config.loss_max, 1.0),
        std::min(state.delay_ema_ms / 100.0, 1.0),
        std::max(-1.0, std::min(1.0, state.gcc_trend)),
        std::max(0.0, std::min(1.0, state.t_remain_norm)),
        1.0
    };
}

double DotFeatures(const std::vector<double>& theta, const std::vector<double>& features) {
    double y = 0.0;
    const size_t n = std::min(theta.size(), features.size());
    for (size_t i = 0; i < n; ++i) {
        y += theta[i] * features[i];
    }
    return y;
}

bool EnsureParentDirectoryExistsForFile(const std::string& file_path) {
    const size_t slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) {
        return true;
    }
    const std::string dir = file_path.substr(0, slash);
    struct stat st;
    if (stat(dir.c_str(), &st) == 0) {
        return S_ISDIR(st.st_mode);
    }
    const size_t parent_slash = dir.find_last_of('/');
    if (parent_slash != std::string::npos && parent_slash > 0) {
        if (!EnsureParentDirectoryExistsForFile(dir)) {
            return false;
        }
    }
    if (mkdir(dir.c_str(), 0755) == 0) {
        return true;
    }
    return errno == EEXIST;
}

std::string ResolveBanditModelPath(const MuLearnerConfig& config) {
    if (!config.bandit_model_path.empty()) {
        return config.bandit_model_path;
    }
    if (config.table_model_path.empty()) {
        return "";
    }
    const std::string& table_path = config.table_model_path;
    const size_t dot = table_path.rfind('.');
    if (dot != std::string::npos) {
        return table_path.substr(0, dot) + "_bandit_theta.csv";
    }
    return table_path + "_bandit_theta.csv";
}
}  // namespace

// ============================================================================
// BanditMuLearner
// ============================================================================

BanditMuLearner::BanditMuLearner(const MuLearnerConfig& config)
    : config_(config), baseline_(0.0), last_mu_(1.0), update_count_(0),
      model_path_(ResolveBanditModelPath(config)) {
    theta_ = config_.initial_theta;
    if (theta_.size() < kBanditFeatureDim) {
        theta_.resize(kBanditFeatureDim, 0.0);
    }

    if (!model_path_.empty()) {
        LoadThetaCsv(model_path_);
    }
    
    if (config_.rng_seed >= 0) {
        rng_.seed(static_cast<uint32_t>(config_.rng_seed & 0xffffffffu));
    } else {
        std::random_device rd;
        rng_.seed(rd());
    }
    
    std::cout << "=== BanditMuLearner Initialized (extended state, dim="
              << kBanditFeatureDim << ") ===" << std::endl;
    std::cout << "  mu_range: [" << config_.mu_min << ", " << config_.mu_max << "]" << std::endl;
    std::cout << "  learning_rate: " << config_.learning_rate << std::endl;
    std::cout << "  exploration_sigma: " << config_.exploration_sigma << std::endl;
    std::cout << "  baseline_decay: " << config_.baseline_decay << std::endl;
    std::cout << "  episode_smooth_reward: " << (config_.episode_smooth_reward ? "yes" : "no") << std::endl;
    std::cout << "  advantage_normalize: " << (config_.advantage_normalize ? "yes" : "no") << std::endl;
    std::cout << "  rng_seed: " << (config_.rng_seed >= 0 ? std::to_string(config_.rng_seed)
                                                           : std::string("random_device"))
              << std::endl;
    if (!model_path_.empty()) {
        std::cout << "  model_path: " << model_path_ << std::endl;
    }
    std::cout << "====================================" << std::endl;
}

MuAction BanditMuLearner::Act(const MuState& state) {
    const std::vector<double> features = MuStateFeatures(state, config_);
    const double y = DotFeatures(theta_, features);
    const double sigmoid_y = 1.0 / (1.0 + std::exp(-y));
    
    double mu_base = config_.mu_min + (config_.mu_max - config_.mu_min) * sigmoid_y;
    
    double mu_final = mu_base;
    if (config_.exploration_enabled && config_.exploration_sigma > 0) {
        std::normal_distribution<double> noise(0.0, config_.exploration_sigma);
        mu_final = mu_base + noise(rng_);
    }
    
    mu_final = std::max(config_.mu_min, std::min(config_.mu_max, mu_final));
    
    last_mu_ = mu_final;
    last_state_ = state;
    last_features_ = features;
    last_sigmoid_ = sigmoid_y;
    
    return MuAction(mu_final, 0.0);
}

void BanditMuLearner::Observe(const MuExperience& exp) {
    pending_experiences_.push_back(exp);
}

double BanditMuLearner::ClipReward(double reward) const {
    if (config_.reward_clip_max > 0.0) {
        return std::max(-config_.reward_clip_max,
                        std::min(config_.reward_clip_max, reward));
    }
    return reward;
}

double BanditMuLearner::EpisodeMeanReward() const {
    if (episode_rewards_.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (double r : episode_rewards_) {
        sum += r;
    }
    return sum / static_cast<double>(episode_rewards_.size());
}

void BanditMuLearner::UpdateRewardStats(double raw_reward) {
    if (!config_.advantage_normalize) {
        return;
    }
    const double decay = config_.reward_var_decay;
    if (!has_reward_stats_) {
        reward_run_mean_ = raw_reward;
        reward_run_var_ = 1.0;
        has_reward_stats_ = true;
        return;
    }
    const double delta = raw_reward - reward_run_mean_;
    reward_run_mean_ = decay * reward_run_mean_ + (1.0 - decay) * raw_reward;
    const double delta2 = raw_reward - reward_run_mean_;
    reward_run_var_ = decay * reward_run_var_ + (1.0 - decay) * delta * delta2;
    reward_run_var_ = std::max(reward_run_var_, config_.advantage_norm_eps);
}

double BanditMuLearner::NormalizeAdvantage(double advantage) const {
    if (!config_.advantage_normalize) {
        return advantage;
    }
    return advantage / std::sqrt(reward_run_var_ + config_.advantage_norm_eps);
}

void BanditMuLearner::ProcessExperience(const MuExperience& exp, double reward_signal) {
    UpdateRewardStats(reward_signal);

    baseline_ = config_.baseline_decay * baseline_
                + (1.0 - config_.baseline_decay) * reward_signal;

    double advantage = NormalizeAdvantage(reward_signal - baseline_);
    if (config_.advantage_clip > 0.0) {
        advantage = std::max(-config_.advantage_clip,
                             std::min(config_.advantage_clip, advantage));
    }

    const std::vector<double> features = MuStateFeatures(exp.state, config_);
    const double y = DotFeatures(theta_, features);
    const double sigmoid_y = 1.0 / (1.0 + std::exp(-y));
    const double sigmoid_grad = sigmoid_y * (1.0 - sigmoid_y);
    const double scale = (config_.mu_max - config_.mu_min) * sigmoid_grad;

    std::vector<double> grad(kBanditFeatureDim, 0.0);
    for (size_t i = 0; i < kBanditFeatureDim; ++i) {
        grad[i] = scale * features[i];
    }

    double grad_norm = 0.0;
    for (double g : grad) {
        grad_norm += g * g;
    }
    grad_norm = std::sqrt(grad_norm);
    if (grad_norm > config_.grad_clip) {
        const double clip_scale = config_.grad_clip / grad_norm;
        for (auto& g : grad) {
            g *= clip_scale;
        }
    }

    const double mu_pred =
        config_.mu_min + (config_.mu_max - config_.mu_min) * sigmoid_y;
    const double surrogate_loss = -advantage * mu_pred;
    last_surrogate_loss_ = surrogate_loss;

    const std::vector<double> theta_before = theta_;
    double theta_norm_sq = 0.0;
    for (double t : theta_before) {
        theta_norm_sq += t * t;
    }
    BanditTrainingStep step;
    step.update = update_count_ + 1;
    step.reward = reward_signal;
    step.baseline = baseline_;
    step.advantage = advantage;
    step.surrogate_loss = surrogate_loss;
    step.abs_advantage = std::abs(advantage);
    step.mu_pred = mu_pred;
    step.theta_norm = std::sqrt(theta_norm_sq);
    step.delta_mu = has_last_logged_mu_pred_
                        ? std::abs(mu_pred - last_logged_mu_pred_)
                        : 0.0;

    for (size_t i = 0; i < kBanditFeatureDim; ++i) {
        theta_[i] += config_.learning_rate * advantage * grad[i];
    }

    double delta_sq = 0.0;
    for (size_t i = 0; i < kBanditFeatureDim; ++i) {
        const double d = theta_[i] - theta_before[i];
        delta_sq += d * d;
    }
    step.delta_theta_norm = std::sqrt(delta_sq);
    training_trace_.push_back(step);
    last_logged_mu_pred_ = mu_pred;
    has_last_logged_mu_pred_ = true;

    update_count_++;

    if (config_.learning_rate_decay > 0.0 && config_.learning_rate_decay < 1.0) {
        config_.learning_rate =
            std::max(config_.learning_rate_min, config_.learning_rate * config_.learning_rate_decay);
    }
    if (config_.exploration_decay > 0.0 && config_.exploration_decay < 1.0 &&
        config_.exploration_sigma > config_.exploration_sigma_min) {
        config_.exploration_sigma =
            std::max(config_.exploration_sigma_min,
                     config_.exploration_sigma * config_.exploration_decay);
    }

    NS_LOG_DEBUG("BanditMuLearner update: reward=" << reward_signal
                << ", baseline=" << baseline_ << ", advantage=" << advantage);
}

void BanditMuLearner::MaybeUpdate() {
    if (pending_experiences_.empty()) {
        return;
    }

    for (const auto& exp : pending_experiences_) {
        const double raw_reward = ClipReward(exp.reward);
        episode_rewards_.push_back(raw_reward);
        const double reward_signal = config_.episode_smooth_reward
                                         ? EpisodeMeanReward()
                                         : raw_reward;
        ProcessExperience(exp, reward_signal);
    }

    pending_experiences_.clear();
    TouchModelFile();
}

void BanditMuLearner::EndEpisode() {
    episode_rewards_.clear();
}

void BanditMuLearner::TouchModelFile() {
    if (!config_.table_update_enabled || !config_.table_persistent || model_path_.empty()) {
        return;
    }
    SaveThetaCsv(model_path_);
}

bool BanditMuLearner::SaveThetaCsv(const std::string& filename) const {
    EnsureParentDirectoryExistsForFile(filename);
    std::ofstream file(filename);
    if (!file.is_open()) {
        NS_LOG_ERROR("Cannot open bandit theta file: " << filename);
        return false;
    }
    file << "# BanditMuLearner persistent theta (Route A, dim=" << kBanditFeatureDim << ")\n";
    file << "baseline,update_count\n";
    file << baseline_ << "," << update_count_ << "\n";
    file << "theta\n";
    for (size_t i = 0; i < theta_.size(); ++i) {
        if (i > 0) {
            file << ",";
        }
        file << theta_[i];
    }
    file << "\n";
    file.close();
    std::cout << "[BanditMuLearner] Saved theta to " << filename << std::endl;
    return true;
}

bool BanditMuLearner::OutputTrainingTraceCsv(const std::string& filename) const {
    if (training_trace_.empty()) {
        return false;
    }
    EnsureParentDirectoryExistsForFile(filename);
    std::ofstream file(filename);
    if (!file.is_open()) {
        NS_LOG_ERROR("Cannot open bandit training trace file: " << filename);
        return false;
    }
    file << "# BanditMuLearner per-update training trace\n";
    file << "# surrogate_loss = -advantage * mu_pred (policy-gradient surrogate)\n";
    file << "# delta_theta_norm = ||theta_t - theta_{t-1}|| after each update\n";
    file << "update,reward,baseline,advantage,surrogate_loss,abs_advantage,mu_pred,theta_norm,delta_theta_norm,delta_mu\n";
    for (const auto& step : training_trace_) {
        file << step.update << ","
             << step.reward << ","
             << step.baseline << ","
             << step.advantage << ","
             << step.surrogate_loss << ","
             << step.abs_advantage << ","
             << step.mu_pred << ","
             << step.theta_norm << ","
             << step.delta_theta_norm << ","
             << step.delta_mu << "\n";
    }
    file.close();
    std::cout << "[BanditMuLearner] Saved training trace (" << training_trace_.size()
              << " steps) to " << filename << std::endl;
    return true;
}

bool BanditMuLearner::LoadThetaCsv(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        return false;
    }
    std::string line;
    bool loaded = false;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (line.rfind("baseline,", 0) == 0) {
            continue;
        }
        if (line == "theta") {
            if (!std::getline(file, line)) {
                break;
            }
            std::stringstream ss(line);
            std::string item;
            std::vector<double> values;
            while (std::getline(ss, item, ',')) {
                try {
                    values.push_back(std::stod(item));
                } catch (...) {
                }
            }
            if (!values.empty()) {
                theta_ = values;
                if (theta_.size() < kBanditFeatureDim) {
                    theta_.resize(kBanditFeatureDim, 0.0);
                }
                loaded = true;
            }
            continue;
        }
        if (line.find(',') != std::string::npos && line.find("baseline") == std::string::npos) {
            std::stringstream ss(line);
            std::string baseline_str;
            std::string update_str;
            if (std::getline(ss, baseline_str, ',') && std::getline(ss, update_str, ',')) {
                try {
                    baseline_ = std::stod(baseline_str);
                    update_count_ = static_cast<uint32_t>(std::stoul(update_str));
                } catch (...) {
                }
            }
        }
    }
    if (loaded) {
        std::cout << "[BanditMuLearner] Loaded theta from " << filename
                  << " (updates=" << update_count_ << ", baseline=" << baseline_ << ")"
                  << std::endl;
    }
    return loaded;
}

double BanditMuLearner::CurrentMu() const {
    return last_mu_;
}

std::string BanditMuLearner::GetStatusString() const {
    std::ostringstream oss;
    oss << "theta=[";
    for (size_t i = 0; i < theta_.size(); ++i) {
        if (i > 0) {
            oss << ",";
        }
        oss << std::fixed << std::setprecision(4) << theta_[i];
    }
    oss << "], baseline=" << baseline_
        << ", updates=" << update_count_;
    if (!model_path_.empty()) {
        oss << ", model_path=" << model_path_;
    }
    return oss.str();
}

double BanditMuLearner::GetThetaNorm() const {
    double norm = 0.0;
    for (double t : theta_) {
        norm += t * t;
    }
    return std::sqrt(norm);
}

double BanditMuLearner::GetBaseline() const {
    return baseline_;
}

} // namespace oscc