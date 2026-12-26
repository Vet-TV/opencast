#include "audio/audio_devices.hpp"
#include "audio/audio_pipeline.hpp"
#include "audio/deepfilter_engine.hpp"
#include "audio/voice_fx.hpp"
#include "core/config.hpp"
#include "core/gpu_probe.hpp"
#include "core/logger.hpp"
#include "core/model_registry.hpp"
#include "ui/app_ui.hpp"
#include "video/v4l2_device.hpp"
#include "video/video_pipeline.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {
std::atomic<bool> g_shutdown{false};
void handle_signal(int) { g_shutdown.store(true); }

void print_usage() {
    std::cout
        << "OpenCast " << OPENCAST_VERSION << " (" << OPENCAST_VARIANT << ")\n"
        << "Usage: opencast [options]\n"
        << "  (no args)                 Launch Studio GUI\n"
        << "  --daemon                  Run headless virtual audio + camera service\n"
        << "  --doctor [--json]         Print system & GPU diagnostics\n"
        << "  --list-devices            List audio & camera devices\n"
        << "  --list-models             List AI models and install status\n"
        << "  --download-model <id>     Download & SHA-256 verify a model\n"
        << "  --download-starter-models Download DeepFilterNet3, YuNet, and IS-Net\n"
        << "  --install-cuda-runtime    Download ONNX Runtime GPU bundle (thin build)\n"
        << "  --self-test               Run headless synthetic audio & video verification\n"
        << "  --version                 Print version and exit\n"
        << "  --help                    Show this help\n";
}

int run_self_test(const opencast::AppConfig& cfg) {
    using namespace opencast;
    std::cout << "[self-test] OpenCast " << OPENCAST_VERSION << " (" << OPENCAST_VARIANT << ")\n";
    auto probe = probe_system();
    std::cout << "[self-test] OS=" << probe.os_pretty
              << " ORT=" << (probe.ort_lib_found ? probe.ort_lib_path : "MISSING")
              << " CUDA_EP=" << (probe.ort_cuda_provider_lib_found ? "yes" : "no") << "\n";
    if (!probe.ort_lib_found) {
        std::cerr << "[self-test] FAIL: libonnxruntime.so not found\n";
        return 1;
    }

    // 1. Voice FX DSP check
    VoiceFxProcessor vfx;
    std::vector<float> audio(960, 0.0f);
    for (size_t i = 0; i < audio.size(); ++i) {
        audio[i] = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 48000.0f);
    }
    vfx.process_inplace(audio.data(), audio.size(), 48000.0f, cfg.voice_fx);
    auto m = VoiceFxProcessor::compute_meters(audio.data(), audio.size());
    if (!std::isfinite(m.rms_db) || m.rms_db < -40.0f) {
        std::cerr << "[self-test] FAIL: unexpected VoiceFX meter " << m.rms_db << " dB\n";
        return 1;
    }
    std::cout << "[self-test] Audio DSP OK (RMS=" << m.rms_db << " dB, Peak=" << m.peak_db << " dB)\n";

    // 2. Synthetic camera pipeline check (runs real ONNX models if installed)
    AppConfig vcfg = cfg;
    vcfg.use_test_camera = true;
    vcfg.bg_mode = BgMode::Blur;
    vcfg.relight_enabled = true;
    vcfg.enhance_enabled = true;
    vcfg.sharpen = 0.3f;
    std::vector<uint8_t> rgb;
    std::string ep;
    if (!VideoPipeline::run_single_synthetic_frame(vcfg, rgb, 640, 360, &ep)) {
        std::cerr << "[self-test] FAIL: synthetic video pipeline failed\n";
        return 1;
    }
    std::cout << "[self-test] Video pipeline OK (640x360, " << rgb.size() << " bytes, EP=" << ep << ")\n";
    std::cout << "[self-test] PASS\n";
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    using namespace opencast;
    // Match nvidia-smi PCI bus ordering on hybrid/Optimus laptops (e.g., MSI laptops).
    ::setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 0);
    AppConfig cfg;
    load_config(cfg);

    if (argc > 1) {
        std::string arg = argv[1];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        if (arg == "--version" || arg == "-v") {
            std::cout << "OpenCast " << OPENCAST_VERSION << " (" << OPENCAST_VARIANT << ")\n";
            return 0;
        }
        if (arg == "--doctor") {
            bool as_json = (argc > 2 && std::string(argv[2]) == "--json");
            auto p = probe_system();
            std::cout << (as_json ? format_system_probe_json(p) : format_system_probe_text(p)) << "\n";
            return 0;
        }
        if (arg == "--list-devices") {
            std::cout << "Audio Sources:\n";
            for (const auto& s : list_audio_sources(false, true)) {
                std::cout << "  " << (s.is_default ? "* " : "  ") << s.name << " — " << s.description << "\n";
            }
            std::cout << "Audio Sinks:\n";
            for (const auto& s : list_audio_sinks(true)) {
                std::cout << "  " << (s.is_default ? "* " : "  ") << s.name << " — " << s.description << "\n";
            }
            std::cout << "Video Devices:\n";
            for (const auto& d : list_video_devices()) {
                std::cout << "  " << d.path << " — " << d.card << " [" << d.driver
                          << (d.is_virtual ? ", virtual" : ", physical") << "]\n";
            }
            return 0;
        }
        if (arg == "--list-models") {
            std::cout << "Models directory: " << paths::models_dir().string() << "\n";
            for (const auto& m : model_catalog()) {
                std::cout << "  " << m.id << " [" << m.license << "] "
                          << (is_model_installed(m.id) ? "INSTALLED" : "missing")
                          << " — " << m.display_name << "\n";
            }
            return 0;
        }
        if (arg == "--download-model") {
            if (argc < 3) {
                std::cerr << "Missing model ID\n";
                return 1;
            }
            std::filesystem::path out;
            std::string err;
            if (!download_model(argv[2], &out, &err)) {
                std::cerr << "Download failed: " << err << "\n";
                return 1;
            }
            std::cout << "Installed: " << out.string() << "\n";
            return 0;
        }
        if (arg == "--download-starter-models") {
            const char* starter[] = {"deepfilternet3", "yunet", "isnet"};
            int rc = 0;
            for (const char* id : starter) {
                std::filesystem::path out;
                std::string err;
                std::cout << "Fetching " << id << "...\n";
                if (!download_model(id, &out, &err)) {
                    std::cerr << "Failed " << id << ": " << err << "\n";
                    rc = 1;
                } else {
                    std::cout << "  OK: " << out.string() << "\n";
                }
            }
            return rc;
        }
        if (arg == "--install-cuda-runtime") {
            auto p = probe_system();
            int maj = (p.cuda_driver_version >= 13000) ? 13 : 12;
            std::string err;
            if (!install_cuda_runtime(maj, &err)) {
                std::cerr << "CUDA runtime install failed: " << err << "\n";
                return 1;
            }
            std::cout << "Installed CUDA runtime to " << paths::cuda_runtime_dir().string() << "\n";
            std::cout << "Restart OpenCast to activate the CUDA execution provider.\n";
            return 0;
        }
        if (arg == "--self-test") {
            return run_self_test(cfg);
        }
        if (arg == "--daemon") {
            std::signal(SIGINT, handle_signal);
            std::signal(SIGTERM, handle_signal);
            AudioPipeline audio;
            VideoPipeline video;
            audio.update_config(cfg);
            video.update_config(cfg);
            std::string aerr;
            if (!audio.start_mic(&aerr)) {
                OC_LOG_WARN("daemon", "Mic pipeline not started: " + aerr);
            }
            video.start();
            OC_LOG_INFO("daemon", "OpenCast daemon running. Press Ctrl+C to stop.");
            while (!g_shutdown.load()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
            video.stop();
            audio.stop_all();
            return 0;
        }
        std::cerr << "Unknown option: " << arg << "\n";
        print_usage();
        return 1;
    }

    return run_gui_app(cfg);
}
