#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace opencast {

struct GpuDeviceInfo {
    int index = 0;
    std::string name;
    uint64_t total_mem_bytes = 0;
    std::string source; // "libcuda", "nvidia-smi"
};

struct SystemProbe {
    std::string os_pretty;
    std::string arch;
    std::string package_env;       // "native", "appimage", "flatpak", "snap"
    std::string build_variant;     // "thin", "cuda"
    bool libcuda_present = false;
    int cuda_driver_version = 0;   // e.g. 12040 -> 12.4
    std::vector<GpuDeviceInfo> gpus;
    bool pactl_present = false;
    bool pw_loopback_present = false;
    bool pipewire_running = false;
    bool v4l2loopback_loaded = false;
    std::vector<std::string> loopback_devices;
    std::vector<std::string> physical_cameras;
    bool ort_lib_found = false;
    std::string ort_lib_path;
    bool ort_cuda_provider_lib_found = false;
    bool cuda_runtime_downloaded = false;
    std::string cuda_runtime_path;
    bool x11_display_set = false;
};

SystemProbe probe_system();
std::string format_system_probe_text(const SystemProbe& p);
std::string format_system_probe_json(const SystemProbe& p);
std::string detect_package_env();
bool command_exists(const std::string& cmd);
// Safe fork/execvp helper capturing stdout (no shell).
bool run_exec_capture(const std::vector<std::string>& args, std::string& stdout_out, int* exit_code = nullptr);

} // namespace opencast
