#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <fstream>
#include <cstring>
#include <cerrno>
#include <vector>
#include <string>

#include "ns3/webrtc-defines.h"
#include "simulation.h"
#include "ns3/log.h"

using namespace oscc;
using namespace ns3;

NS_LOG_COMPONENT_DEFINE("webrtc-static");

namespace {

struct CoutRestorer {
    std::streambuf* saved;
    std::ofstream* log_file;
    CoutRestorer(std::streambuf* buf, std::ofstream* file) : saved(buf), log_file(file) {}
    ~CoutRestorer() {
        if (saved) {
            std::cout.rdbuf(saved);
        }
        if (log_file && log_file->is_open()) {
            log_file->close();
        }
    }
};

bool TraceFileExists(const std::string& path) {
    std::ifstream f(path);
    return f.good();
}

std::string GetCwdPrefix() {
    char cwd_buf[512] = {0};
    if (getcwd(cwd_buf, sizeof(cwd_buf)) != cwd_buf) {
        return "";
    }
    std::string cwd(cwd_buf);
    if (!cwd.empty() && cwd.back() != '/') {
        cwd.push_back('/');
    }
    return cwd;
}

std::string ResolvePathUnderCwd(const std::string& path) {
    if (path.empty() || path[0] == '/') {
        return path;
    }
    return GetCwdPrefix() + path;
}

bool EnsureDirectoryExists(const std::string& dir_path) {
    if (dir_path.empty()) {
        return true;
    }
    struct stat st;
    if (stat(dir_path.c_str(), &st) == 0) {
        return S_ISDIR(st.st_mode);
    }
    const size_t slash = dir_path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        if (!EnsureDirectoryExists(dir_path.substr(0, slash))) {
            return false;
        }
    }
    if (mkdir(dir_path.c_str(), 0755) == 0) {
        return true;
    }
    return errno == EEXIST;
}

bool EnsureParentDirectoryExists(const std::string& file_path) {
    const size_t slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0) {
        return true;
    }
    return EnsureDirectoryExists(file_path.substr(0, slash));
}

bool ArgHasPrefix(const char* arg, const char* prefix) {
    return arg && std::strncmp(arg, prefix, std::strlen(prefix)) == 0;
}

// train_episodes>1 时每轮独立子进程运行，避免 WebRTC 重复 teardown 触发 SIGSEGV
int RunTrainingEpisodesInSubprocess(int argc, char* argv[], uint32_t train_episodes,
                                    const std::string& instance) {
    int failed_episodes = 0;
    for (uint32_t ep = 1; ep <= train_episodes; ++ep) {
        std::vector<std::string> child_args;
        child_args.emplace_back(argv[0]);
        bool train_episodes_set = false;

        for (int i = 1; i < argc; ++i) {
            const char* arg = argv[i];
            if (ArgHasPrefix(arg, "--train_episodes=")) {
                child_args.emplace_back("--train_episodes=1");
                train_episodes_set = true;
                continue;
            }
            if (std::strcmp(arg, "--train_episodes") == 0 && i + 1 < argc) {
                child_args.emplace_back("--train_episodes=1");
                train_episodes_set = true;
                ++i;
                continue;
            }
            if (ArgHasPrefix(arg, "--it=")) {
                child_args.emplace_back(std::string("--it=") + instance + "_ep"
                                        + std::to_string(ep));
                continue;
            }
            child_args.push_back(arg);
        }
        if (!train_episodes_set) {
            child_args.emplace_back("--train_episodes=1");
        }

        std::vector<char*> c_argv;
        c_argv.reserve(child_args.size() + 1);
        for (auto& item : child_args) {
            c_argv.push_back(const_cast<char*>(item.c_str()));
        }
        c_argv.push_back(nullptr);

        std::cerr << "[progress] Spawning training episode " << ep << "/"
                  << train_episodes << " (it=" << instance << "_ep" << ep << ")"
                  << std::endl;
        const pid_t pid = fork();
        if (pid < 0) {
            std::perror("fork");
            return 1;
        }
        if (pid == 0) {
            execv(argv[0], c_argv.data());
            std::perror("execv");
            _exit(127);
        }

        int status = 0;
        if (waitpid(pid, &status, 0) < 0) {
            std::perror("waitpid");
            return 1;
        }
        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
            std::cerr << "[progress] Episode " << ep << "/" << train_episodes
                      << " finished successfully" << std::endl;
            continue;
        }

        ++failed_episodes;
        std::cerr << "ERROR: Episode " << ep << "/" << train_episodes << " failed";
        if (WIFEXITED(status)) {
            std::cerr << " (exit " << WEXITSTATUS(status) << ")";
        } else if (WIFSIGNALED(status)) {
            std::cerr << " (signal " << WTERMSIG(status) << ")";
        }
        std::cerr << std::endl;
    }
    return failed_episodes > 0 ? 1 : 0;
}

}  // namespace

int main(int argc, char* argv[]) {
    // 设置默认参数（先解析参数，再初始化 ns-3 日志，避免无效 trace 时析构崩溃）
    std::string mode("simu");
    std::string topo("change");
    std::string instance("default_instance");
    std::string trace_file("");
    std::string frame_weight("1280");
    std::string frame_height("720");
    std::string max_bandwidth("10");
    std::string loss_rate("0.01");
    std::string folder("trace_results");
    std::string bandwidth_scale("1.0");
    std::string oscc_enabled("false");
    std::string learner_enabled_str("false");
    std::string learner_type("table");
    std::string fps_str("30");
    std::string frame_trace_output("");
    std::string skip_frame_str("false");
    std::string mu_table_model_path("");
    std::string learner_mu_min_str("0.5");
    std::string frame_terminal_weight_str("1.0");
    std::string table_lookup_str("false");
    std::string loss_window_s_str("1.0");
    std::string burst_loss_window_s_str("0.15");
    std::string mu_probe_boost_max_str("1.05");
    std::string mu_congestion_burst_loss_str("0.04");
    std::string mu_congestion_window_loss_str("0.025");
    std::string mu_delay_rise_ms_str("15.0");
    std::string group_loss_penalty_str("0.5");
    std::string train_episodes_str("1");
    std::string bandit_model_path("");
    std::string model_dir("models");
    std::string eval_only_str("false");
    
    // 解析命令行参数
    CommandLine cmd;
    cmd.AddValue("m", "mode", mode);
    cmd.AddValue("topo", "topology", topo);
    cmd.AddValue("it", "instance", instance);
    cmd.AddValue("trace", "trace file path", trace_file);
    cmd.AddValue("mb", "max_bandwidth", max_bandwidth);
    cmd.AddValue("ls", "loss_rate", loss_rate);
    cmd.AddValue("folder", "folder name to collect data", folder);
    cmd.AddValue("mu", "bandwidth_scale_factor", bandwidth_scale);
    cmd.AddValue("oscc", "enable OSCC dynamic mu adjustment", oscc_enabled);
    cmd.AddValue("learner", "enable lightweight RL learner for mu (replaces OSCC)", learner_enabled_str);
    cmd.AddValue("learner_type", "learner type: 'table' (default, Rt-loss lookup), 'bandit', or 'mlp'/'torch'", learner_type);
    cmd.AddValue("frame_trace", "frame trace output file path", frame_trace_output);
    cmd.AddValue("fps", "frame rate", fps_str);
    cmd.AddValue("skip", "enable skip frame logic", skip_frame_str);
    cmd.AddValue("mu_table_model", "persistent global Rt-loss->mu table model path", mu_table_model_path);
    cmd.AddValue("learner_mu_min", "minimum mu for learner/table (default 0.5)", learner_mu_min_str);
    cmd.AddValue("frame_terminal_weight", "weight for frame terminal reward", frame_terminal_weight_str);
    cmd.AddValue("table_lookup", "use Rt-loss mu matrix lookup from mu_table_model (no update unless --learner=true)", table_lookup_str);
    cmd.AddValue("loss_window_s", "GCC loss sliding window length in seconds (default 1.0)", loss_window_s_str);
    cmd.AddValue("burst_loss_window_s", "short burst loss window for mu feedback (default 0.15)", burst_loss_window_s_str);
    cmd.AddValue("mu_probe_boost_max", "max mu when safe to probe above GCC (default 1.05)", mu_probe_boost_max_str);
    cmd.AddValue("under_util_boost_max", "alias for mu_probe_boost_max (deprecated)", mu_probe_boost_max_str);
    cmd.AddValue("mu_congestion_burst_loss", "burst loss threshold to reduce mu (default 0.04)", mu_congestion_burst_loss_str);
    cmd.AddValue("mu_congestion_window_loss", "window loss threshold to reduce mu (default 0.025)", mu_congestion_window_loss_str);
    cmd.AddValue("mu_delay_rise_ms", "delay rise vs EMA to reduce mu (default 15.0 ms)", mu_delay_rise_ms_str);
    cmd.AddValue("group_loss_penalty", "Rt-group reward penalty weight alpha for group loss", group_loss_penalty_str);
    cmd.AddValue("train_episodes", "number of sequential training episodes on same trace/model", train_episodes_str);
    cmd.AddValue("bandit_model", "persistent Bandit theta model path (default: <model_dir>/<it>_bandit_theta.csv)", bandit_model_path);
    cmd.AddValue("model_dir", "directory for learner model save/load (default: models, relative to ns-3.31 cwd)", model_dir);
    cmd.AddValue("eval_only", "Bandit inference only: load theta, no online update, no exploration", eval_only_str);
    
    cmd.Parse(argc, argv);
    
    // 解析布尔参数
    bool oscc_mode = (oscc_enabled == "true" || oscc_enabled == "1" || oscc_enabled == "yes");
    bool learner_mode = (learner_enabled_str == "true" || learner_enabled_str == "1" || learner_enabled_str == "yes");
    bool skip_frame_enabled = (skip_frame_str == "true" || skip_frame_str == "1" || skip_frame_str == "yes");
    bool table_lookup_mode = (table_lookup_str == "true" || table_lookup_str == "1" || table_lookup_str == "yes");
    bool eval_only_mode = (eval_only_str == "true" || eval_only_str == "1" || eval_only_str == "yes");
    if (eval_only_mode) {
        if (learner_mode) {
            std::cout << "NOTE: --eval_only=true overrides --learner=true (inference only, no update)" << std::endl;
        }
        learner_mode = false;
        table_lookup_mode = true;
        if (learner_type != "bandit") {
            std::cout << "NOTE: --eval_only forces --learner_type=bandit" << std::endl;
            learner_type = "bandit";
        }
    }
    if (learner_mode) {
        table_lookup_mode = true;
    }
    
    // 验证必要参数（在 ns-3 日志/WebRTC 初始化之前完成）
    if (trace_file.empty()) {
        std::cerr << "ERROR: No trace file specified. Use --trace=<file_path>" << std::endl;
        std::cerr << "Example:\n  ./waf --run \"webrtc-TFMN-AC-RL1 "
                  << "--trace=traces/traces/AItrans/AItrans_0.log "
                  << "--learner=true --folder=results --it=test1\"" << std::endl;
        return 1;
    }

    if (!TraceFileExists(trace_file)) {
        std::cerr << "ERROR: Trace file does not exist or cannot be read: " << trace_file << std::endl;
        std::cerr << "Use a real path, e.g. traces/traces/AItrans/AItrans_0.log" << std::endl;
        return 1;
    }

    // 重定向 std::cout 到日志文件
    std::ofstream log_file("webrtc_simulation.log");
    std::streambuf* cout_buffer = std::cout.rdbuf();
    std::cout.rdbuf(log_file.rdbuf());
    CoutRestorer cout_guard(cout_buffer, &log_file);

    std::cout << "=== WebRTC TraceAll-Frame with Real Frame Analysis, Bandwidth Scaling and RL State Management Starting ===" << std::endl;

    LogComponentEnable("webrtc-static", LOG_LEVEL_ALL);
    LogComponentEnable("WebrtcSender", LOG_LEVEL_ALL);
    LogComponentEnable("WebrtcReceiver", LOG_LEVEL_ALL);

    // 设置控制器类型
    ns3::TimeConollerType controller_type = ns3::TimeConollerType::SIMU_CONTROLLER;
    if (mode == "simu") {
        webrtc_register_clock();
        std::cout << "Using SIMU controller" << std::endl;
    } else if (mode == "emu") {
        controller_type = ns3::TimeConollerType::EMU_CONTROLLER;
        GlobalValue::Bind("SimulatorImplementationType", StringValue("ns3::RealtimeSimulatorImpl")); 
        std::cout << "Using EMU controller" << std::endl;
    } else {
        std::cerr << "Unknown mode: " << mode << std::endl;
        return 1;
    }
    
    // 转换参数类型
    double mu, mb, ls, learner_mu_min, frame_terminal_weight, loss_window_s;
    double burst_loss_window_s, mu_probe_boost_max, mu_congestion_burst_loss;
    double mu_congestion_window_loss, mu_delay_rise_ms, group_loss_penalty_weight;
    uint32_t fps, train_episodes;
    try {
        mb = std::stod(max_bandwidth);
        ls = std::stod(loss_rate);
        mu = std::stod(bandwidth_scale);
        learner_mu_min = std::stod(learner_mu_min_str);
        frame_terminal_weight = std::stod(frame_terminal_weight_str);
        loss_window_s = std::stod(loss_window_s_str);
        burst_loss_window_s = std::stod(burst_loss_window_s_str);
        mu_probe_boost_max = std::stod(mu_probe_boost_max_str);
        mu_congestion_burst_loss = std::stod(mu_congestion_burst_loss_str);
        mu_congestion_window_loss = std::stod(mu_congestion_window_loss_str);
        mu_delay_rise_ms = std::stod(mu_delay_rise_ms_str);
        group_loss_penalty_weight = std::stod(group_loss_penalty_str);
        train_episodes = static_cast<uint32_t>(std::stoul(train_episodes_str));
        fps = std::stoul(fps_str);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: Invalid parameter format: " << e.what() << std::endl;
        return 1;
    }
    if (loss_window_s <= 0.0) {
        std::cerr << "ERROR: loss_window_s must be positive, got " << loss_window_s << std::endl;
        return 1;
    }
    if (burst_loss_window_s <= 0.0 || burst_loss_window_s > loss_window_s) {
        std::cerr << "ERROR: burst_loss_window_s must be in (0, loss_window_s], got "
                  << burst_loss_window_s << std::endl;
        return 1;
    }
    if (mu_probe_boost_max < 1.0 || mu_probe_boost_max > 1.5) {
        std::cerr << "ERROR: mu_probe_boost_max must be in [1.0, 1.5], got "
                  << mu_probe_boost_max << std::endl;
        return 1;
    }
    if (mu_congestion_burst_loss <= 0.0 || mu_congestion_burst_loss > 1.0) {
        std::cerr << "ERROR: mu_congestion_burst_loss must be in (0, 1], got "
                  << mu_congestion_burst_loss << std::endl;
        return 1;
    }
    if (mu_congestion_window_loss <= 0.0 || mu_congestion_window_loss > 1.0) {
        std::cerr << "ERROR: mu_congestion_window_loss must be in (0, 1], got "
                  << mu_congestion_window_loss << std::endl;
        return 1;
    }
    if (mu_delay_rise_ms <= 0.0) {
        std::cerr << "ERROR: mu_delay_rise_ms must be positive, got "
                  << mu_delay_rise_ms << std::endl;
        return 1;
    }
    if (group_loss_penalty_weight < 0.0) {
        std::cerr << "ERROR: group_loss_penalty must be >= 0, got "
                  << group_loss_penalty_weight << std::endl;
        return 1;
    }
    if (train_episodes == 0) {
        std::cerr << "ERROR: train_episodes must be >= 1" << std::endl;
        return 1;
    }
    if (eval_only_mode && train_episodes > 1) {
        std::cerr << "ERROR: --eval_only does not support train_episodes > 1" << std::endl;
        return 1;
    }
    
    // 设置默认帧trace输出路径
    if (frame_trace_output.empty()) {
        frame_trace_output = folder + "/" + instance + "_frame_trace.csv";
    }
    if (mu_table_model_path.empty()) {
        mu_table_model_path = "global_rt_loss_mu_matrix.csv";
    }
    if (table_lookup_mode && mu_table_model_path[0] != '/') {
        mu_table_model_path = ResolvePathUnderCwd(mu_table_model_path);
    }

    std::string model_dir_abs = ResolvePathUnderCwd(model_dir);
    if (!model_dir_abs.empty() && model_dir_abs.back() == '/') {
        model_dir_abs.pop_back();
    }
    EnsureDirectoryExists(model_dir_abs);

    const bool bandit_learner = (learner_type == "bandit");
    if (bandit_model_path.empty()) {
        if (bandit_learner) {
            bandit_model_path = model_dir_abs + "/" + instance + "_bandit_theta.csv";
        } else if (!mu_table_model_path.empty()) {
            const size_t dot = mu_table_model_path.rfind('.');
            if (dot != std::string::npos) {
                bandit_model_path = mu_table_model_path.substr(0, dot) + "_bandit_theta.csv";
            } else {
                bandit_model_path = mu_table_model_path + "_bandit_theta.csv";
            }
        }
    } else if (bandit_model_path[0] != '/') {
        if (bandit_model_path.find('/') == std::string::npos) {
            bandit_model_path = model_dir_abs + "/" + bandit_model_path;
        } else {
            bandit_model_path = ResolvePathUnderCwd(bandit_model_path);
        }
    }
    if (!bandit_model_path.empty()) {
        EnsureParentDirectoryExists(bandit_model_path);
    }

    std::cout << "Starting single trace simulation with real frame analysis..." << std::endl;
    std::cout << "Max bandwidth: " << mb << " Mbps" << std::endl;
    std::cout << "Loss rate: " << ls << std::endl;
    std::cout << "OSCC mode: " << (oscc_mode ? "ENABLED" : "disabled") << std::endl;
    std::cout << "Table lookup: " << (table_lookup_mode ? "ENABLED (Rt-loss matrix)" : "disabled") << std::endl;
    std::cout << "Learner update: " << (learner_mode ? "ENABLED (online table update)" : "disabled") << std::endl;
    if (table_lookup_mode || learner_mode) {
        std::cout << "Learner type: " << learner_type << std::endl;
        if (table_lookup_mode && !oscc_mode) {
            std::cout << "GCC loss probe: ENABLED (" << loss_window_s
                      << "s time window for table lookup loss input)" << std::endl;
        }
    }
    if (learner_mode) {
        std::cout << "Initial bandwidth scale factor μ: " << mu << " (table will be updated online)" << std::endl;
    } else if (table_lookup_mode) {
        std::cout << "Initial μ from matrix lookup (no online update)" << std::endl;
    } else if (oscc_mode) {
        std::cout << "Initial bandwidth scale factor μ: " << mu << " (will be dynamically adjusted)" << std::endl;
    } else {
        std::cout << "Bandwidth scale factor μ: " << mu << std::endl;
    }
    std::cout << "FPS: " << fps << std::endl;
    std::cout << "Skip frame: " << (skip_frame_enabled ? "ENABLED" : "DISABLED") << std::endl;
    std::cout << "Frame trace output: " << frame_trace_output << std::endl;
    std::cout << "Mu table model path: " << mu_table_model_path << std::endl;
    std::cout << "Learner mu_min: " << learner_mu_min << std::endl;
    std::cout << "Frame terminal weight: " << frame_terminal_weight << std::endl;
    std::cout << "GCC loss window: " << loss_window_s << "s" << std::endl;
    std::cout << "Burst loss window: " << burst_loss_window_s << "s" << std::endl;
    std::cout << "Mu probe boost max: " << mu_probe_boost_max << std::endl;
    std::cout << "Mu congestion burst/window loss: " << mu_congestion_burst_loss
              << " / " << mu_congestion_window_loss << std::endl;
    std::cout << "Mu delay rise threshold: " << mu_delay_rise_ms << " ms" << std::endl;
    std::cout << "Group loss penalty alpha: " << group_loss_penalty_weight << std::endl;
    std::cout << "Train episodes: " << train_episodes << std::endl;
    if (eval_only_mode) {
        std::cout << "Eval only: ENABLED (Bandit lookup, no update, no exploration)" << std::endl;
    }
    if (bandit_learner || !bandit_model_path.empty()) {
        std::cout << "Model directory: " << model_dir_abs << std::endl;
    }
    if (!bandit_model_path.empty()) {
        std::cout << "Bandit model path: " << bandit_model_path << std::endl;
    }

    if (train_episodes > 1) {
        std::cout << "Multi-episode training uses one subprocess per episode "
                     "(avoids WebRTC teardown crash)." << std::endl;
        return RunTrainingEpisodesInSubprocess(argc, argv, train_episodes, instance);
    }
    
    for (uint32_t ep = 1; ep <= train_episodes; ++ep) {
        std::string run_instance = instance;
        std::string run_frame_trace = frame_trace_output;
        std::cerr << "[progress] Starting episode " << ep << "/" << train_episodes << std::endl;
        const bool exit_process_when_done = true;
        run_single_trace_simulation(trace_file, run_instance, controller_type, 1, mb, ls, folder, mu, oscc_mode,
                                   fps, run_frame_trace, skip_frame_enabled, learner_mode, learner_type,
                                   mu_table_model_path, learner_mu_min, frame_terminal_weight, table_lookup_mode,
                                   loss_window_s, burst_loss_window_s, mu_probe_boost_max,
                                   mu_congestion_burst_loss, mu_congestion_window_loss, mu_delay_rise_ms,
                                   group_loss_penalty_weight, bandit_model_path, exit_process_when_done);
    }
    
    std::cout << "=== WebRTC TraceAll-Frame with Real Frame Analysis Completed Successfully ===" << std::endl;
    std::cerr << "[progress] All episodes finished, exiting normally" << std::endl;

    // 正常结束（支持 train_episodes>1 多轮持续学习）
    return 0;
}
