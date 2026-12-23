#pragma once

#include <array>
#include <filesystem>
#include <string>

namespace opencast {

#ifndef OPENCAST_VERSION
#define OPENCAST_VERSION "0.1.0"
#endif

#ifndef OPENCAST_VARIANT
#define OPENCAST_VARIANT "thin"
#endif

enum class BgMode {
    Off = 0,
    Blur = 1,
    Replace = 2,
    Remove = 3,
};

enum class PerfPreset {
    Ultra = 0,
    Quality = 1,
    Balanced = 2,
    Performance = 3,
    CpuBalanced = 4,
    CpuLight = 5,
};

enum class ProviderPref {
    Auto = 0,
    Cuda = 1,
    TensorRt = 2,
    Cpu = 3,
};

struct VoiceFxConfig {
    bool hpf_enabled = true;
    float hpf_hz = 80.0f;
    bool gate_enabled = false;
    float gate_threshold_db = -42.0f;
    float warmth = 0.0f;          // 0.0 .. 1.0
    bool compressor_enabled = false;
    bool limiter_enabled = true;
    float gain_db = 0.0f;         // -18.0 .. +18.0
};

struct AppConfig {
    // Audio
    std::string mic_device;
    std::string speaker_device;
    bool mic_denoise_enabled = true;
    float mic_denoise_strength = 0.85f;
    float mic_atten_lim_db = 100.0f;
    bool speaker_denoise_enabled = false;
    float speaker_denoise_strength = 0.8f;
    VoiceFxConfig voice_fx;

    // Video
    std::string camera_device;
    std::string virtual_cam_device = "/dev/video10";
    int width = 1280;
    int height = 720;
    int fps = 30;
    bool use_test_camera = false;
    bool mirror = true;
    BgMode bg_mode = BgMode::Blur;
    std::array<unsigned char, 3> bg_color_rgb = {0, 255, 0};
    std::string bg_image_path;
    std::string matting_model = "isnet";
    PerfPreset perf_preset = PerfPreset::Balanced;
    float blur_strength = 0.55f;
    float edge_softness = 0.35f;
    int edge_dilate = 0;           // -6 .. +6
    float alpha_threshold = 0.5f;
    float temporal_smooth = 0.45f;
    bool auto_frame_enabled = false;
    float auto_frame_zoom = 1.45f;
    float auto_frame_speed = 0.14f;
    bool relight_enabled = false;
    float relight_intensity = 0.5f;
    bool enhance_enabled = false;
    float lowlight_denoise = 0.0f;
    float skin_smooth = 0.0f;
    float face_enhance = 0.0f;
    float sharpen = 0.0f;
    float vignette = 0.0f;
    bool eye_assist_enabled = false;
    float eye_assist_intensity = 0.45f;
    float preview_split_compare = 0.0f; // 0 = full processed, 0..1 = split line

    // Compute
    ProviderPref provider_pref = ProviderPref::Auto;
    int gpu_index = 0;
    std::string maxine_sdk_dir;
};

namespace paths {
std::filesystem::path executable_dir();
std::filesystem::path config_dir();
std::filesystem::path cache_dir();
std::filesystem::path data_dir();
std::filesystem::path models_dir();
std::filesystem::path cuda_runtime_dir();
std::filesystem::path default_config_path();
} // namespace paths

const char* bg_mode_name(BgMode mode);
const char* perf_preset_name(PerfPreset preset);
const char* provider_pref_name(ProviderPref pref);

std::string serialize_config(const AppConfig& cfg);
bool deserialize_config(const std::string& json_text, AppConfig& out, std::string* err = nullptr);
bool load_config(AppConfig& out, const std::filesystem::path& path = {});
bool save_config(const AppConfig& cfg, const std::filesystem::path& path = {});

} // namespace opencast
