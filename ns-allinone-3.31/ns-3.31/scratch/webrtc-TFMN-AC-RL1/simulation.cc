#include "simulation.h"
#include "ns3/log.h"
#include "ns3/ipv4-global-routing-helper.h"
#include <unistd.h>
#include <sys/stat.h>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <strings.h>

namespace oscc {

NS_LOG_COMPONENT_DEFINE("Simulation");

static const float startTime = 0.001;

static double EnvDouble(const char* name, double default_val) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_val;
    }
    try {
        return std::stod(value);
    } catch (...) {
        return default_val;
    }
}

static bool EnvBool(const char* name, bool default_val = false) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_val;
    }
    return std::strcmp(value, "1") == 0 || strcasecmp(value, "true") == 0
        || strcasecmp(value, "yes") == 0;
}

static int64_t EnvInt64(const char* name, int64_t default_val) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_val;
    }
    try {
        return static_cast<int64_t>(std::stoll(value));
    } catch (...) {
        return default_val;
    }
}

static void ApplyBanditEnvConfig(MuLearnerConfig& config) {
    config.learning_rate = EnvDouble("OSCC_BANDIT_LR", config.learning_rate);
    config.learning_rate_min = EnvDouble("OSCC_BANDIT_LR_MIN", config.learning_rate_min);
    config.learning_rate_decay = EnvDouble("OSCC_BANDIT_LR_DECAY", config.learning_rate_decay);
    config.exploration_sigma = EnvDouble("OSCC_BANDIT_EXPLORATION_SIGMA", config.exploration_sigma);
    config.exploration_sigma_min =
        EnvDouble("OSCC_BANDIT_EXPLORATION_SIGMA_MIN", config.exploration_sigma_min);
    config.exploration_decay = EnvDouble("OSCC_BANDIT_EXPLORATION_DECAY", config.exploration_decay);
    config.baseline_decay = EnvDouble("OSCC_BANDIT_BASELINE_DECAY", config.baseline_decay);
    config.grad_clip = EnvDouble("OSCC_BANDIT_GRAD_CLIP", config.grad_clip);
    config.advantage_clip = EnvDouble("OSCC_BANDIT_ADVANTAGE_CLIP", config.advantage_clip);
    config.reward_clip_max = EnvDouble("OSCC_BANDIT_REWARD_CLIP", config.reward_clip_max);
    config.episode_smooth_reward =
        EnvBool("OSCC_BANDIT_EPISODE_SMOOTH_REWARD", config.episode_smooth_reward);
    config.advantage_normalize =
        EnvBool("OSCC_BANDIT_ADVANTAGE_NORMALIZE", config.advantage_normalize);
    config.reward_var_decay = EnvDouble("OSCC_BANDIT_REWARD_VAR_DECAY", config.reward_var_decay);
    config.advantage_norm_eps = EnvDouble("OSCC_BANDIT_ADVANTAGE_NORM_EPS", config.advantage_norm_eps);
    // Prefer OSCC_BANDIT_SEED; fall back to OSCC_LEARNER_SEED.
    if (std::getenv("OSCC_BANDIT_SEED") != nullptr && std::getenv("OSCC_BANDIT_SEED")[0] != '\0') {
        config.rng_seed = EnvInt64("OSCC_BANDIT_SEED", config.rng_seed);
    } else {
        config.rng_seed = EnvInt64("OSCC_LEARNER_SEED", config.rng_seed);
    }
}

std::string GetTraceFolderName(const std::string& trace_file_path) {
    std::string path = trace_file_path;
    size_t last_slash = path.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        path = path.substr(0, last_slash);
        last_slash = path.find_last_of("/\\");
        if (last_slash != std::string::npos) {
            return path.substr(last_slash + 1);
        }
    }
    return "unknown_trace";
}

std::unique_ptr<WebrtcSessionManager> CreateWebrtcSessionManager(
    webrtc::TimeController* controller,
    uint32_t max_rate, uint32_t min_rate, uint32_t start_rate,
    uint32_t h, uint32_t w, uint32_t fps) {
    std::unique_ptr<WebrtcSessionManager> webrtc_manager(
        new WebrtcSessionManager(controller, min_rate, start_rate, max_rate, h, w, fps));
    webrtc_manager->CreateClients();
    return webrtc_manager;
}

void TriggerRLStateCalculation(RLStateManager* rl_manager,
                               BandwidthChanger* bandwidth_changer, 
                               Ptr<ExponentialRandomVariable> interval,
                               double current_loss_rate) {
    Time now = Simulator::Now();
    uint32_t timestamp_ms = static_cast<uint32_t>(now.GetMilliSeconds());
    
    double trace_rtt_ms = 30.0;
    double trace_loss_rate = 0.01;
    
    if (bandwidth_changer != nullptr) {
        trace_rtt_ms = bandwidth_changer->GetRTTAtTime(timestamp_ms);
        trace_loss_rate = bandwidth_changer->GetLossAtTime(timestamp_ms);
    } 
    
    double current_trace_bw = 0.0;
    if (bandwidth_changer != nullptr) {
        current_trace_bw = bandwidth_changer->GetCurrentTraceBandwidth();
    } else {
        current_trace_bw = 20 * 1000000.0;
    }
    
    double current_delay = rl_manager->GetCurrentDelay();
    
    if (rl_manager != nullptr) {
        rl_manager->UpdateNetworkState(current_delay, trace_loss_rate, MilliSeconds(trace_rtt_ms));
    }
    
    double next_interval = interval->GetValue();
    
    if (rl_manager != nullptr && bandwidth_changer != nullptr) {
        Simulator::Schedule(Seconds(next_interval), &TriggerRLStateCalculation,
                           rl_manager, bandwidth_changer, interval, trace_loss_rate);
    }
}

void InstallWebrtcApplication(Ptr<Node> sender,
                              Ptr<Node> receiver,
                              uint16_t send_port,
                              uint16_t recv_port,
                              Time start_app,
                              Time stop_app,
                              WebrtcSessionManager* manager,
                              FrameAwareWebrtcTrace* trace,
                              QoEIntegrationManager* qoe_manager,
                              RLStateManager* rl_manager,
                              double bandwidth_scale_factor,
                              double loss_rate,
                              BandwidthChanger* bandwidth_changer,
                              FramePlayoutManager* frame_playout_manager,
                              bool skip_frame_enabled,
                              std::vector<Ptr<WebrtcSender>>* send_apps_out,
                              std::vector<Ptr<WebrtcReceiver>>* recv_apps_out) {
    std::cout << "\n[DEBUG] InstallWebrtcApplication called" << std::endl;
    std::cout << "  Bandwidth scale factor: " << bandwidth_scale_factor << std::endl;
    std::cout << "  Loss rate: " << loss_rate << std::endl;
    std::cout << "  Skip frame enabled: " << (skip_frame_enabled ? "YES" : "NO") << std::endl;
    
    NS_LOG_INFO("Installing WebRTC application with RL state management and real frame analysis");
    
    Ptr<WebrtcSender> sendApp = CreateObject<WebrtcSender>(manager);
    Ptr<WebrtcReceiver> recvApp = CreateObject<WebrtcReceiver>(manager);
    
    // 集成 FramePlayoutManager
    if (frame_playout_manager && recvApp) {
        recvApp->SetFramePlayoutManager(frame_playout_manager);
        frame_playout_manager->SetSkipFrameEnabled(skip_frame_enabled);
        std::cout << "[DEBUG] FramePlayoutManager set in WebrtcReceiver with skip_enabled=" << skip_frame_enabled << std::endl;
        
        if (sendApp) {
            frame_playout_manager->SetSkipFrameCallback([sendApp](uint32_t target_keyframe_id) {
                std::cout << "[FramePlayoutManager] Skip frame callback triggered, target keyframe: " 
                          << target_keyframe_id << std::endl;
                if (sendApp) {
                    sendApp->SkipToFrame(target_keyframe_id);
                    std::cout << "[FramePlayoutManager] Notified sender to skip to keyframe " 
                              << target_keyframe_id << std::endl;
                }
            });
            std::cout << "[DEBUG] Skip frame callback registered in FramePlayoutManager" << std::endl;
        }
        
        if (qoe_manager) {
            frame_playout_manager->SetPacketReceivedCallback(
                [qoe_manager](const FramePacketInfo& info, const FrameStatistics& stats) {
                    qoe_manager->OnPacketReceived(info, stats);
                }
            );
            
            frame_playout_manager->SetFrameCompleteCallback(
                [qoe_manager](const FrameStatistics& stats) {
                    qoe_manager->OnFrameComplete(stats);
                }
            );
            std::cout << "[DEBUG] QoEIntegrationManager connected to FramePlayoutManager callbacks" << std::endl;
        }
    }
    
    if (sendApp) {
        sendApp->SetBandwidthScaleFactor(bandwidth_scale_factor);
        NS_LOG_INFO("WebrtcSender bandwidth scale factor set to: " << bandwidth_scale_factor);
    }
    
    if (trace && sendApp) {
        sendApp->SetScaledBwTraceFuc(MakeCallback(&FrameAwareWebrtcTrace::OnScaledBandwidth, trace));
        NS_LOG_INFO("Scaled bandwidth callback set for WebrtcSender");
    }
    
    if (qoe_manager) {
        if (rl_manager) qoe_manager->SetRLStateManager(rl_manager);
        if (bandwidth_changer) qoe_manager->SetBandwidthChanger(bandwidth_changer);
        if (sendApp) qoe_manager->SetWebrtcSender(sendApp);
        if (trace) qoe_manager->SetFrameAwareWebrtcTrace(trace);
        
        OSCCController* oscc = qoe_manager->GetOSCCController();
        if (oscc && sendApp) {
            oscc->SetWebrtcSender(sendApp);
            std::cout << "[DEBUG] WebrtcSender set in OSCCController for direct mu application" << std::endl;
        }
    }
    
    if (trace && bandwidth_changer) {
        trace->SetBandwidthChanger(bandwidth_changer);
        std::cout << "[DEBUG] BandwidthChanger set in FrameAwareWebrtcTrace" << std::endl;
    }
    
    if (trace) {
        trace->SetCurrentParameters(bandwidth_scale_factor, loss_rate);
    }
    
    if (rl_manager != nullptr && bandwidth_changer != nullptr) {
        Ptr<ExponentialRandomVariable> interval = CreateObject<ExponentialRandomVariable>();
        interval->SetAttribute("Mean", DoubleValue(0.01));
        Simulator::Schedule(Seconds(0.1), &TriggerRLStateCalculation,
                        rl_manager, bandwidth_changer, interval, loss_rate);
    }
    
    sender->AddApplication(sendApp);
    receiver->AddApplication(recvApp);
    sendApp->Bind(send_port);
    recvApp->Bind(recv_port);
    
    Ptr<Ipv4> ipv4 = receiver->GetObject<Ipv4>();
    Ipv4Address addr = ipv4->GetAddress(1, 0).GetLocal();
    sendApp->ConfigurePeer(addr, recv_port);
    
    ipv4 = sender->GetObject<Ipv4>();
    addr = ipv4->GetAddress(1, 0).GetLocal();
    recvApp->ConfigurePeer(addr, send_port);
    
    if (trace) {
        if (trace->LogFlag() & WebrtcTrace::E_WEBRTC_BW) {
            sendApp->SetBwTraceFuc(MakeCallback(&WebrtcTrace::OnBW, trace));
            std::cout << "[DEBUG] Bandwidth trace callback set for WebrtcSender" << std::endl;
        }
        if (trace->LogFlag() & (WebrtcTrace::E_WEBRTC_OWD | WebrtcTrace::E_WEBRTC_LOSS)) {
            recvApp->SetTraceReceiptPktInfo(MakeCallback(&FrameAwareWebrtcTrace::OnReceiptPktInfo, trace));
            std::cout << "[DEBUG] Packet receipt callback set for WebrtcReceiver" << std::endl;
        }
    }
    
    if (qoe_manager && trace) {
        trace->SetQoEManager(qoe_manager);
        std::cout << "[DEBUG] QoEIntegrationManager set in FrameAwareWebrtcTrace" << std::endl;
    }
    
    if (rl_manager && trace) {
        trace->SetRLStateManager(rl_manager);
        std::cout << "[DEBUG] RLStateManager set in FrameAwareWebrtcTrace" << std::endl;
    }
    
    sendApp->SetStartTime(start_app);
    sendApp->SetStopTime(stop_app);
    recvApp->SetStartTime(start_app);
    recvApp->SetStopTime(stop_app + Seconds(1));
    
    if (send_apps_out) {
        send_apps_out->push_back(sendApp);
    }
    if (recv_apps_out) {
        recv_apps_out->push_back(recvApp);
    }

    std::cout << "[SUCCESS] WebRTC application installed successfully" << std::endl;
}

void test_app_on_p2p(const std::string& instance, TimeConollerType controller_type, int num, 
                     float startapptime, float endapptime, double max_bandwith,
                     TriggerRandomLoss* trigger_loss, BandwidthChanger* changer, 
                     const std::string& trace_filename, double bandwidth_scale_factor,
                     double loss_rate, bool oscc_mode, uint32_t fps,
                     const std::string& frame_trace_output, bool skip_frame_enabled,
                     const std::string& base_output_folder, bool learner_mode,
                     const std::string& learner_type,
                     const std::string& mu_table_model_path,
                     double learner_mu_min,
                     double frame_terminal_weight,
                     bool table_lookup_mode,
                     double loss_window_s,
                     double burst_loss_window_s,
                     double mu_probe_boost_max,
                     double mu_congestion_burst_loss,
                     double mu_congestion_window_loss,
                     double mu_delay_rise_ms,
                     double group_loss_penalty_weight,
                     const std::string& bandit_model_path,
                     bool exit_process_when_done) {
    std::cout << "\n=== test_app_on_p2p started with Real Video Frame Analysis ===" << std::endl;
    std::cout << "Instance: " << instance << std::endl;
    std::cout << "Normalized application time: " << startapptime << "s to " << endapptime << "s" << std::endl;
    std::cout << "Total duration: " << (endapptime - startapptime) << " seconds" << std::endl;
    std::cout << "Max bandwidth: " << max_bandwith << " Mbps" << std::endl;
    std::cout << "Trace file: " << trace_filename << std::endl;
    std::cout << "Bandwidth scale factor μ: " << bandwidth_scale_factor << std::endl;
    std::cout << "Loss rate: " << loss_rate << std::endl;
    std::cout << "Learner mu_min: " << learner_mu_min << std::endl;
    std::cout << "Table lookup: " << (table_lookup_mode ? "ENABLED (Rt-loss matrix)" : "disabled") << std::endl;
    if (table_lookup_mode) {
        std::cout << "Table update (learner): " << (learner_mode ? "ENABLED" : "lookup-only") << std::endl;
        std::cout << "Mu table path: " << mu_table_model_path << std::endl;
    }
    std::cout << "FPS: " << fps << std::endl;
    std::cout << "Skip frame: " << (skip_frame_enabled ? "ENABLED" : "DISABLED") << std::endl;
    std::cout << "GCC loss window: " << loss_window_s << "s" << std::endl;
    std::cout << "Burst loss window: " << burst_loss_window_s << "s" << std::endl;
    std::cout << "Mu probe boost max: " << mu_probe_boost_max << std::endl;
    std::cout << "Mu congestion burst/window loss: " << mu_congestion_burst_loss
              << " / " << mu_congestion_window_loss << std::endl;
    std::cout << "Mu delay rise threshold: " << mu_delay_rise_ms << " ms" << std::endl;

    const double learner_mu_floor = std::min(learner_mu_min, 0.9);
    const double learner_mu_ceil = (table_lookup_mode || learner_mode) ? 1.25 : 1.1;
    std::cout << "Learner/OSCC mu range: [" << learner_mu_floor << ", " << learner_mu_ceil << "]" << std::endl;
    
    NS_ASSERT(startapptime == 0.0);
    
    uint64_t bps = max_bandwith * kBwUnit;
    uint32_t link_delay = 20;
    uint32_t buffer_delay = 15;

    NodeContainer nodes;
    nodes.Create(2);

    PointToPointHelper pointToPoint;
    pointToPoint.SetDeviceAttribute("DataRate", DataRateValue(DataRate(bps)));
    pointToPoint.SetChannelAttribute("Delay", TimeValue(MilliSeconds(link_delay)));
    auto bufSize = std::max<uint32_t>(DEFAULT_PACKET_SIZE, bps * buffer_delay / 8000);
    
    int packets = bufSize / DEFAULT_PACKET_SIZE;
    pointToPoint.SetQueue("ns3::DropTailQueue", "MaxSize", StringValue(std::to_string(5) + "p"));
    NetDeviceContainer devices = pointToPoint.Install(nodes);

    InternetStackHelper stack;
    stack.Install(nodes);

    TrafficControlHelper pfifoHelper;
    uint16_t handle = pfifoHelper.SetRootQueueDisc("ns3::FifoQueueDisc", "MaxSize", StringValue(std::to_string(packets) + "p"));
    pfifoHelper.AddInternalQueues(handle, 1, "ns3::DropTailQueue", "MaxSize", StringValue(std::to_string(packets) + "p"));
    
    TrafficControlHelper tch;
    tch.SetRootQueueDisc("ns3::FifoQueueDisc", "MaxSize", StringValue(std::to_string(packets) + "p"));
    QueueDiscContainer qdiscs = tch.Install(devices);

    Ipv4AddressHelper address;
    std::string nodeip = "10.1.1.0";
    address.SetBase(nodeip.c_str(), "255.255.255.0");
    Ipv4InterfaceContainer interfaces = address.Assign(devices);
    
    if (trigger_loss) {
        trigger_loss->RegisterDevice(devices.Get(1));
        std::cout << "Trigger loss registered on receiver device with rate: " 
                << trigger_loss->GetLossRate() << std::endl;
    }

    if (changer) {
        changer->RegisterDevice(devices.Get(0));
        std::cout << "Bandwidth changer registered on sender device" << std::endl;
        std::cout << "BandwidthChanger object address: " << changer << std::endl;
    } else {
        std::cout << "WARNING: BandwidthChanger is null!" << std::endl;
    }

    std::string webrtc_log_com("_gcc_");
    
    int64_t webrtc_start_us = static_cast<int64_t>(startapptime * 1000000);
    int64_t webrtc_stop_us = static_cast<int64_t>(endapptime * 1000000);
    
    std::cout << "WebRTC controller time: " << webrtc_start_us << "us to " << webrtc_stop_us << "us" << std::endl;
    
    webrtc::TimeController* time_controller = CreateTimeController(
        controller_type == TimeConollerType::SIMU_CONTROLLER ? TimeConollerType::SIMU_CONTROLLER : TimeConollerType::EMU_CONTROLLER, 
        webrtc_start_us, webrtc_stop_us);
    uint32_t max_rate = bps / 1000;

    std::vector<std::unique_ptr<WebrtcSessionManager>> sesssion_manager;
    uint32_t default_frame_height = 1080;
    uint32_t default_frame_width = 1920;
    for (int i = 0; i < num; i++) {
        std::unique_ptr<WebrtcSessionManager> m(CreateWebrtcSessionManager(
            time_controller, max_rate * 0.1, max_rate * 0.2, max_rate, 
            default_frame_height, default_frame_width, fps));
        sesssion_manager.push_back(std::move(m)); 
    }
    
    UtilCalculator* calculator = UtilCalculator::Instance();
    calculator->Enable();
    
    uint16_t sendPort = 5432;
    uint16_t recvPort = 5000;
    
    std::string trace_base_name = trace_filename;
    size_t last_slash = trace_base_name.find_last_of("/\\");
    if (last_slash != std::string::npos) {
        trace_base_name = trace_base_name.substr(last_slash + 1);
    }
    size_t last_dot = trace_base_name.find_last_of(".");
    if (last_dot != std::string::npos) {
        trace_base_name = trace_base_name.substr(0, last_dot);
    }
    
    std::string prefix = instance + "_" + trace_base_name + webrtc_log_com;
    std::vector<FrameAwareWebrtcTrace*> trace_vec;
    std::vector<Ptr<WebrtcSender>> send_apps;
    std::vector<Ptr<WebrtcReceiver>> recv_apps;
    
    // 创建管理器
    std::vector<std::unique_ptr<QoEIntegrationManager>> qoe_managers;
    std::vector<std::unique_ptr<FramePlayoutManager>> frame_playout_managers;
    std::vector<std::unique_ptr<RLStateManager>> rl_managers;
    std::vector<std::unique_ptr<OSCCController>> oscc_controllers;
    std::vector<std::unique_ptr<IMuLearner>> mu_learners;
    
    // 初始化 FramePlayoutManager
    for (int i = 0; i < num; i++) {
        auto pm = std::make_unique<FramePlayoutManager>();
        pm->SetFPS(fps);
        frame_playout_managers.push_back(std::move(pm));
    }
    
    const bool use_mu_table = table_lookup_mode || learner_mode;
    const bool use_table_learner = use_mu_table &&
        (learner_type != "bandit" && learner_type != "mlp" && learner_type != "torch");
    const double learner_initial_mu = use_table_learner ? TableMuLearner::kDefaultCellMu : bandwidth_scale_factor;

    // 初始化 RLStateManager
    for (int i = 0; i < num; i++) {
        auto rl = std::make_unique<RLStateManager>();
        double initial_rtt = 30.0;
        double initial_loss = loss_rate;
        if (changer && !trace_filename.empty()) {
            TraceData initial_trace_data = changer->GetTraceDataAtTime(0);
            initial_rtt = initial_trace_data.rtt;
            initial_loss = initial_trace_data.loss;
        }
        rl->SetParameters(use_mu_table ? learner_initial_mu : bandwidth_scale_factor,
                          loss_rate, MilliSeconds(initial_rtt));
        // 将 frame terminal weight 传入 RLStateManager
        rl->SetFrameTerminalWeight(frame_terminal_weight);
        rl->SetGroupLossPenaltyWeight(group_loss_penalty_weight);
        MuFeedbackPolicyConfig feedback_cfg;
        feedback_cfg.probe_boost_max = mu_probe_boost_max;
        feedback_cfg.congestion_burst_loss = mu_congestion_burst_loss;
        feedback_cfg.congestion_window_loss = mu_congestion_window_loss;
        feedback_cfg.delay_rise_ms = mu_delay_rise_ms;
        rl->SetMuFeedbackPolicy(feedback_cfg);
        rl->SetGainShapingEnabled(use_mu_table || learner_mode);
        MuGainPolicyConfig gain_cfg;
        gain_cfg.rt_ref = 4.0;
        gain_cfg.loss_safe = 0.04;
        gain_cfg.k_up = 0.10;
        gain_cfg.k_down = 0.18;
        gain_cfg.mu_up_max = 1.08;
        gain_cfg.mu_down_min = 0.82;
        gain_cfg.target_up_cap_ratio = 1.06;
        gain_cfg.max_rise_ratio_per_step = 0.05;
        gain_cfg.max_fall_ratio_per_step = 0.05;
        gain_cfg.target_hold_floor_bps = 200000.0;
        gain_cfg.trace_cap_ratio = 1.06;
        gain_cfg.under_util_cap_ratio = 1.06;
        gain_cfg.under_util_max_rise_ratio = 0.05;
        gain_cfg.under_util_probe_gap_frac = 0.08;
        gain_cfg.probe_loss_max = 0.02;
        gain_cfg.under_util_threshold = 0.40;
        gain_cfg.gain_apply_interval_ms = 80.0;
        gain_cfg.gcc_collapse_cooldown_ms = 3000.0;
        gain_cfg.target_ema_alpha = 0.40;
        gain_cfg.rt_slew_drop_frac = 0.30;
        gain_cfg.rt_bw_applied_blend = 0.70;
        gain_cfg.gcc_bw_floor_bps = 100000.0;
        rl->SetMuGainPolicy(gain_cfg);
        rl->SetCurrentLossRate(initial_loss);
        rl_managers.push_back(std::move(rl));
    }
    
    // 初始化 OSCCController（μ 动态调整 与 GCC 丢包滑动窗口 可分离）
    const bool oscc_mu_enabled = oscc_mode && !learner_mode && !table_lookup_mode;
    const bool gcc_loss_probe = table_lookup_mode || oscc_mu_enabled;
    for (int i = 0; i < num; i++) {
        auto oscc = std::make_unique<OSCCController>();
        oscc->SetParameters(0.01, learner_mu_floor, learner_mu_ceil, bandwidth_scale_factor);
        oscc->SetLossProbeEnabled(gcc_loss_probe);
        oscc->SetLossWindowSeconds(loss_window_s);
        oscc->SetBurstLossWindowSeconds(burst_loss_window_s);
        oscc->SetEnabled(oscc_mu_enabled);
        if (oscc_mu_enabled) {
            rl_managers[i]->SetOSCCController(oscc.get());
        }
        oscc_controllers.push_back(std::move(oscc));
    }
    if (table_lookup_mode && gcc_loss_probe) {
        std::cout << "GCC loss sliding window: ENABLED (" << loss_window_s
                  << "s time window, for Rt-loss mu lookup)" << std::endl;
        std::cout << "OSCC dynamic mu: " << (oscc_mu_enabled ? "ENABLED" : "disabled (table lookup)") << std::endl;
    }
    
    // 初始化 MuLearner / Rt-loss 查表
    if (use_mu_table) {
        std::cout << "\n=== Initializing Mu table (type: " << learner_type
                  << ", update=" << (learner_mode ? "on" : "off") << ") ===" << std::endl;
        for (int i = 0; i < num; i++) {
            MuLearnerConfig config;
            config.mu_min = learner_mu_floor;
            config.mu_max = learner_mu_ceil;
            config.learning_rate = 0.01;
            config.exploration_sigma = 0.05;
            config.baseline_decay = 0.95;
            config.grad_clip = 1.0;
            config.rt_max = 20.0;
            config.loss_max = 0.2;
            config.initial_theta = std::vector<double>(7, 0.0);
            config.table_model_path = mu_table_model_path;
            config.bandit_model_path = bandit_model_path;
            config.table_persistent = true;
            config.table_enforce_monotonic = EnvBool("OSCC_TABLE_MONOTONIC", false);
            config.table_update_enabled = learner_mode;
            
            std::unique_ptr<IMuLearner> learner;

            if (learner_type == "mlp" || learner_type == "torch") {
                config.initial_mu = std::max(learner_mu_floor, std::min(learner_mu_ceil, bandwidth_scale_factor));
#ifdef OSCC_USE_TORCH
                learner = std::make_unique<TorchMLPMuLearner>(config);
                std::cout << "MuLearner " << i << " created as TorchMLPMuLearner (2->16->8->1)" << std::endl;
#else
                std::cerr << "ERROR: TorchMLPMuLearner requested but OSCC_USE_TORCH not defined!" << std::endl;
                std::cerr << "Falling back to TableMuLearner..." << std::endl;
                learner = std::make_unique<TableMuLearner>(config);
#endif
            } else if (learner_type == "bandit") {
                config.initial_mu = std::max(learner_mu_floor, std::min(learner_mu_ceil, bandwidth_scale_factor));
                ApplyBanditEnvConfig(config);
                auto bandit = std::make_unique<BanditMuLearner>(config);
                if (!learner_mode) {
                    bandit->SetExplorationEnabled(false);
                    std::cout << "MuLearner " << i << " Bandit eval mode: exploration OFF, update OFF" << std::endl;
                }
                learner = std::move(bandit);
                std::cout << "MuLearner " << i << " created as BanditMuLearner (policy gradient)" << std::endl;
            } else {
                config.initial_mu = TableMuLearner::kDefaultCellMu;
                ApplyBanditEnvConfig(config);
                auto table = std::make_unique<TableMuLearner>(config);
                if (!learner_mode) {
                    table->SetExplorationEnabled(false);
                    std::cout << "MuLearner " << i
                              << " Table eval mode: exploration OFF, update OFF" << std::endl;
                }
                learner = std::move(table);
                std::cout << "MuLearner " << i << " created as TableMuLearner ((Rt,loss)->mu lookup)" << std::endl;
                std::cout << "  table lr=" << config.learning_rate
                          << " baseline_decay=" << config.baseline_decay << std::endl;
            }
            
            rl_managers[i]->SetMuLearner(learner.get(), learner_mode);
            mu_learners.push_back(std::move(learner));
            
            std::cout << "MuLearner " << i << " connected (lookup"
                      << (learner_mode ? "+update" : " only") << ")" << std::endl;
        }
        std::cout << "================================\n" << std::endl;
    }
    
    // 初始化 QoEIntegrationManager
    for (int i = 0; i < num; i++) {
        auto qoe = std::make_unique<QoEIntegrationManager>();
        qoe->SetRLStateManager(rl_managers[i].get());
        qoe->SetBandwidthChanger(changer);
        
        if (use_mu_table && i < static_cast<int>(mu_learners.size())) {
            qoe->SetMuLearner(mu_learners[i].get(), true);
        }
        if (i < static_cast<int>(oscc_controllers.size()) && oscc_controllers[i]) {
            qoe->SetOSCCController(oscc_controllers[i].get());
        }
        qoe->SetGainShapingEnabled(use_mu_table || learner_mode);
        qoe_managers.push_back(std::move(qoe));
    }

    for (int i = 0; i < num; i++) {
        QoEIntegrationManager* qoe_ptr = qoe_managers[i].get();
        rl_managers[i]->SetMuGainChangeCallback(
            [qoe_ptr](const MuGainPair& gain, uint32_t gcc_bw_bps) {
                if (qoe_ptr) {
                    qoe_ptr->ApplyMuGainToSender(gain, gcc_bw_bps, 0.0, 0.0);
                }
            });
    }
        
    for (int i = 0; i < num; i++) {
        std::string log = prefix + std::to_string(i + 1);
        const double trace_initial_mu = use_mu_table ? learner_initial_mu : bandwidth_scale_factor;
        FrameAwareWebrtcTrace* trace = new FrameAwareWebrtcTrace(qoe_managers[i].get(), rl_managers[i].get(), trace_initial_mu);
        trace_vec.push_back(trace);
        
        trace->SetCurrentParameters(trace_initial_mu, loss_rate);
        
        if (i < static_cast<int>(oscc_controllers.size()) && oscc_controllers[i]) {
            trace->SetOSCCController(oscc_controllers[i].get());
        }
        
        trace->Log(log, WebrtcTrace::E_WEBRTC_BW | WebrtcTrace::E_WEBRTC_LOSS | WebrtcTrace::E_WEBRTC_OWD);
        
        if (qoe_managers[i] && changer) {
            qoe_managers[i]->SetBandwidthChanger(changer);
        }
        
        if (trace && changer) {
            trace->SetBandwidthChanger(changer);
        }
        
        InstallWebrtcApplication(nodes.Get(0), nodes.Get(1), sendPort, recvPort,
                    Seconds(startapptime), Seconds(endapptime),
                sesssion_manager.at(i).get(), trace, 
                qoe_managers[i].get(), rl_managers[i].get(), 
                trace_initial_mu, loss_rate, changer,
                frame_playout_managers[i].get(),
                skip_frame_enabled,
                &send_apps,
                &recv_apps);
        
        sendPort++;
        recvPort++;
    }

    float simulation_stop_time = endapptime + 10.0;
    
    std::cout << "Simulator will stop at: " << simulation_stop_time << " seconds" << std::endl;
    
    Simulator::Stop(Seconds(simulation_stop_time));
    uint64_t last = get_os_millis();
    
    std::cout << "Starting simulation..." << std::endl;
    Simulator::Run();
    std::cout << "Simulation completed at: " << Simulator::Now().GetSeconds() << " seconds" << std::endl;
    
    // 导出 Trace
    for (int i = 0; i < num; i++) {
        std::string trace_output_file = frame_trace_output;
        if (trace_output_file.empty()) {
            trace_output_file = base_output_folder + "/" + prefix + std::to_string(i + 1) + "_frame_playout_trace.csv";
        }
        frame_playout_managers[i]->ExportFrameTrace(trace_output_file);
        
        std::string bw_history_file = base_output_folder + "/" + prefix + std::to_string(i + 1) + "_bandwidth_history.csv";
        qoe_managers[i]->OutputBandwidthHistory(bw_history_file);
        
        std::string bw_stats_file = base_output_folder + "/" + prefix + std::to_string(i + 1) + "_mu=" + 
                                std::to_string(bandwidth_scale_factor) + "_L=" + 
                                std::to_string(loss_rate) + "_bandwidth_statistics.csv";
        trace_vec[i]->OutputBandwidthStatistics(bw_stats_file, loss_rate);

        rl_managers[i]->OutputStateRecords(base_output_folder + "/" + prefix + std::to_string(i + 1), bandwidth_scale_factor, loss_rate);
        rl_managers[i]->OutputRtGroupRewards(base_output_folder + "/" + prefix + std::to_string(i + 1), bandwidth_scale_factor, loss_rate);
        
        if (use_mu_table && i < static_cast<int>(mu_learners.size()) && mu_learners[i] &&
            (learner_mode || table_lookup_mode)) {
            rl_managers[i]->OutputLearnerLog(base_output_folder + "/" + prefix + std::to_string(i + 1), bandwidth_scale_factor, loss_rate);
            std::cout << "[Simulation] Final learner status for instance " << i << ": " 
                      << mu_learners[i]->GetStatusString() << std::endl;
        }
        
        if (oscc_mode && !learner_mode && !table_lookup_mode &&
            i < static_cast<int>(oscc_controllers.size()) && oscc_controllers[i]) {
            std::string mu_trace_file = base_output_folder + "/" + prefix + std::to_string(i + 1) + "_OSCC_mu_trace.csv";
            oscc_controllers[i]->OutputMuTrace(mu_trace_file);
        }
        if (i < static_cast<int>(oscc_controllers.size()) && oscc_controllers[i]) {
            std::string qoe_file = base_output_folder + "/" + prefix + std::to_string(i + 1) + "_OSCC_qoe.csv";
            // Prefer QoEIntegrationManager export which delegates to OSCCController when appropriate
            if (i < static_cast<int>(qoe_managers.size()) && qoe_managers[i]) {
                qoe_managers[i]->OutputFrameQoE(qoe_file);
            } else {
                oscc_controllers[i]->OutputFrameQoE(qoe_file);
            }
        }
    }
    
    Simulator::Destroy();
    std::cout << "Simulator destroyed" << std::endl;
    std::cerr << "[progress] Simulator destroyed" << std::endl;

    if (time_controller) {
        delete time_controller;
        time_controller = nullptr;
    }
    std::cerr << "[progress] TimeController deleted" << std::endl;

    {
        int64_t last_stamp = calculator->GetLastReceiptMillis();
        int64_t channnel_bit = 0;

        if (changer) {
            changer->TotalThroughput(MilliSeconds(last_stamp), channnel_bit);
        } else if (last_stamp > startapptime * 1000) {
            const double duration_seconds = (last_stamp - startapptime * 1000) / 1000.0;
            channnel_bit = static_cast<int64_t>(bps * duration_seconds);
        }

        calculator->CalculateUtil(prefix, channnel_bit);
    }

    for (auto it = trace_vec.begin(); it != trace_vec.end(); it++) {
        FrameAwareWebrtcTrace* trace = (*it);
        delete trace;
    }
    trace_vec.clear();

    const uint32_t elapse = (get_os_millis() - last);
    std::cout << "run time millis: " << elapse << std::endl;
    std::cerr << "[progress] test_app_on_p2p finished (wall " << elapse << " ms)" << std::endl;

    if (exit_process_when_done) {
        std::cerr << "[progress] Process exit (_exit) to skip libwebrtc/ns-3 teardown hang" << std::endl;
        std::cout.flush();
        std::cerr.flush();
        _exit(0);
    }

    std::cerr << "[progress] WARNING: falling through WebRTC teardown (may crash); "
                 "use train_episodes subprocess mode or single-episode _exit" << std::endl;
}

void run_single_trace_simulation(const std::string& trace_file, const std::string& instance, 
                                 TimeConollerType controller_type, int num, double max_bandwith,
                                 double loss_rate, const std::string& base_output_folder,
                                 double bandwidth_scale_factor, bool oscc_mode,
                                 uint32_t fps, const std::string& frame_trace_output,
                                 bool skip_frame_enabled, bool learner_mode,
                                 const std::string& learner_type,
                                 const std::string& mu_table_model_path,
                                 double learner_mu_min,
                                 double frame_terminal_weight,
                                 bool table_lookup_mode,
                                 double loss_window_s,
                                 double burst_loss_window_s,
                                 double mu_probe_boost_max,
                                 double mu_congestion_burst_loss,
                                 double mu_congestion_window_loss,
                                 double mu_delay_rise_ms,
                                 double group_loss_penalty_weight,
                                 const std::string& bandit_model_path,
                                 bool exit_process_when_done) {
    std::cout << "\n==========================================" << std::endl;
    std::cout << "Starting simulation for: " << trace_file << std::endl;
    std::cout << "Instance: " << instance << std::endl;
    std::cout << "Max bandwidth: " << max_bandwith << " Mbps" << std::endl;
    std::cout << "Loss rate: " << loss_rate << " (THIS SHOULD BE 0.01, 0.02, etc.)" << std::endl;
    std::cout << "OSCC mode: " << (oscc_mode ? "ENABLED (dynamic μ adjustment)" : "disabled") << std::endl;
    std::cout << "Learner mode (table update): " << (learner_mode ? "ENABLED" : "disabled") << std::endl;
    std::cout << "Table lookup mode: " << (table_lookup_mode ? "ENABLED" : "disabled") << std::endl;
    if (learner_mode) {
        std::cout << "Initial bandwidth scale factor μ: " << bandwidth_scale_factor << " (will be learned online)" << std::endl;
    } else if (oscc_mode) {
        std::cout << "Initial bandwidth scale factor μ: " << bandwidth_scale_factor << " (will be dynamically adjusted)" << std::endl;
    } else {
        std::cout << "Bandwidth scale factor μ: " << bandwidth_scale_factor << std::endl;
    }
    std::cout << "FPS: " << fps << std::endl;
    std::cout << "Skip frame: " << (skip_frame_enabled ? "ENABLED" : "DISABLED") << std::endl;
    std::cout << "Frame trace output: " << (frame_trace_output.empty() ? "auto-generated" : frame_trace_output) << std::endl;
    std::cout << "Learner mu_min: " << learner_mu_min << std::endl;
    std::cout << "Frame terminal weight: " << frame_terminal_weight << std::endl;
    std::cout << "GCC loss window: " << loss_window_s << "s" << std::endl;
    std::cout << "Burst loss window: " << burst_loss_window_s << "s" << std::endl;
    std::cout << "Mu probe boost max: " << mu_probe_boost_max << std::endl;
    std::cout << "Mu congestion burst/window loss: " << mu_congestion_burst_loss
              << " / " << mu_congestion_window_loss << std::endl;
    std::cout << "Mu delay rise threshold: " << mu_delay_rise_ms << " ms" << std::endl;
    std::cout << "Group loss penalty weight: " << group_loss_penalty_weight << std::endl;
    if (!bandit_model_path.empty()) {
        std::cout << "Bandit model path: " << bandit_model_path << std::endl;
    }
    std::cout << "Base output folder: " << base_output_folder << std::endl;
    std::cout << "==========================================" << std::endl;
    
    std::string data_result_folder = base_output_folder;
    
    std::cout << "Using output path: " << data_result_folder << std::endl;
    
    std::string create_dir_cmd = "mkdir -p " + data_result_folder;
    int result = system(create_dir_cmd.c_str());
    if (result != 0) {
        std::cerr << "Warning: Failed to create directory: " << data_result_folder << std::endl;
    } else {
        std::cout << "Confirmed output directory: " << data_result_folder << std::endl;
    }
    
    {
        std::string full_output_path = data_result_folder;
        
        // 如果不是绝对路径，则拼接当前工作目录
        if (data_result_folder.empty() || data_result_folder[0] != '/') {
            char buffer[128] = {0};
            if (getcwd(buffer, sizeof(buffer)) != buffer) {
                std::cerr << "Path error" << std::endl;
                return;
            }
            std::string ns3_path(buffer, ::strlen(buffer));
            if ('/' != ns3_path.back()) {
                ns3_path.push_back('/');
            }
            full_output_path = ns3_path + data_result_folder;
        }
        
        std::cout << "Setting output folder to: " << full_output_path << std::endl;
        set_webrtc_trace_folder(full_output_path);
    }
    
    std::unique_ptr<TriggerRandomLoss> triggerloss = nullptr;
    std::unique_ptr<BandwidthChanger> changer = nullptr;

    std::cout << "Configuring packet loss rate: " << loss_rate << std::endl;
    
    Config::SetDefault("ns3::RateErrorModel::ErrorRate", DoubleValue(loss_rate));
    Config::SetDefault("ns3::RateErrorModel::ErrorUnit", StringValue("ERROR_UNIT_PACKET"));
    Config::SetDefault("ns3::BurstErrorModel::ErrorRate", DoubleValue(loss_rate));
    Config::SetDefault("ns3::BurstErrorModel::BurstSize", StringValue("ns3::UniformRandomVariable[Min=1|Max=3]"));
    
    triggerloss.reset(new TriggerRandomLoss(loss_rate));
    
    changer.reset(new BandwidthChanger());
    
    std::cout << "Reading and normalizing trace file..." << std::endl;
    std::pair<float, float> during_time = changer->ConfigwithReadNetworkTrace(max_bandwith * kBwUnit, trace_file);
    
    if (during_time.second <= 0) {
        std::cerr << "ERROR: Failed to read trace file or file is empty: " << trace_file << std::endl;
        return;
    }
    
    changer->Start();
    if (triggerloss) {
        triggerloss->SetBandwidthChanger(changer.get());
        triggerloss->SetUseTraceLoss(true);
        triggerloss->SetUpdateInterval(100);
        triggerloss->Start();
        std::cout << "TriggerRandomLoss started with initial rate: " << loss_rate << std::endl;
        std::cout << "  Dynamic loss update from trace: ENABLED" << std::endl;
        std::cout << "  Update interval: 100ms" << std::endl;
    }
    
    float startapptime = during_time.first;
    float endapptime = during_time.second;
    
    std::cout << "Normalized simulation time range: " << startapptime << "s to " << endapptime << "s" << std::endl;
    std::cout << "Total simulation duration: " << (endapptime - startapptime) << "s" << std::endl;
    
    test_app_on_p2p(instance, controller_type, num, startapptime, endapptime, 
                   max_bandwith, triggerloss.get(), changer.get(), trace_file, 
                   bandwidth_scale_factor, loss_rate, oscc_mode,
                   fps, frame_trace_output, skip_frame_enabled,
                   base_output_folder, learner_mode, learner_type,
                   mu_table_model_path, learner_mu_min,
                   frame_terminal_weight, table_lookup_mode, loss_window_s,
                   burst_loss_window_s, mu_probe_boost_max, mu_congestion_burst_loss,
                   mu_congestion_window_loss, mu_delay_rise_ms,
                   group_loss_penalty_weight, bandit_model_path,
                   exit_process_when_done);
    
    std::cout << "Simulation completed successfully" << std::endl;
    std::cerr << "[progress] Simulation completed successfully for instance: " << instance << std::endl;
    
    if (triggerloss) {
        triggerloss.reset();
    }
    if (changer) {
        changer.reset();
    }
}

} // namespace oscc