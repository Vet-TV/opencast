#include "core/config.hpp"
#include "core/logger.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unistd.h>

namespace opencast {

using json = nlohmann::json;

namespace {
std::string get_env_str(const char* name) {
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string();
}

std::filesystem::path home_dir() {
    std::string h = get_env_str("HOME");
    if (!h.empty()) return std::filesystem::path(h);
    return std::filesystem::path("/tmp");
}

template <typename T>
void read_opt(const json& j, const char* key, T& dst) {
    auto it = j.find(key);
    if (it != j.end() && !it->is_null()) {
        try {
            dst = it->get<T>();
        } catch (...) {
        }
    }
}

void read_bg_mode(const json& j, const char* key, BgMode& dst) {
    auto it = j.find(key);
    if (it == j.end()) return;
    if (it->is_string()) {
        std::string s = it->get<std::string>();
        if (s == "off" || s == "Off") dst = BgMode::Off;
        else if (s == "blur" || s == "Blur") dst = BgMode::Blur;
        else if (s == "replace" || s == "Replace") dst = BgMode::Replace;
        else if (s == "remove" || s == "Remove") dst = BgMode::Remove;
    } else if (it->is_number_integer()) {
        int v = std::clamp(it->get<int>(), 0, 3);
        dst = static_cast<BgMode>(v);
    }
}

void read_perf_preset(const json& j, const char* key, PerfPreset& dst) {
    auto it = j.find(key);
    if (it == j.end()) return;
    if (it->is_string()) {
        std::string s = it->get<std::string>();
        if (s == "ultra" || s == "Ultra") dst = PerfPreset::Ultra;
        else if (s == "quality" || s == "Quality") dst = PerfPreset::Quality;
        else if (s == "balanced" || s == "Balanced") dst = PerfPreset::Balanced;
        else if (s == "performance" || s == "Performance") dst = PerfPreset::Performance;
        else if (s == "cpu_balanced" || s == "CpuBalanced") dst = PerfPreset::CpuBalanced;
        else if (s == "cpu_light" || s == "CpuLight") dst = PerfPreset::CpuLight;
    } else if (it->is_number_integer()) {
        int v = std::clamp(it->get<int>(), 0, 5);
        dst = static_cast<PerfPreset>(v);
    }
}

void read_provider_pref(const json& j, const char* key, ProviderPref& dst) {
    auto it = j.find(key);
    if (it == j.end()) return;
    if (it->is_string()) {
        std::string s = it->get<std::string>();
        if (s == "auto" || s == "Auto") dst = ProviderPref::Auto;
        else if (s == "cuda" || s == "Cuda") dst = ProviderPref::Cuda;
        else if (s == "tensorrt" || s == "TensorRt") dst = ProviderPref::TensorRt;
        else if (s == "cpu" || s == "Cpu") dst = ProviderPref::Cpu;
    } else if (it->is_number_integer()) {
        int v = std::clamp(it->get<int>(), 0, 3);
        dst = static_cast<ProviderPref>(v);
    }
}
} // namespace

namespace paths {

std::filesystem::path executable_dir() {
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        return std::filesystem::path(buf).parent_path();
    }
    return std::filesystem::current_path();
}

std::filesystem::path config_dir() {
    std::string override_dir = get_env_str("OPENCAST_CONFIG_DIR");
    if (!override_dir.empty()) return override_dir;

    std::string snap_user_data = get_env_str("SNAP_USER_DATA");
    if (!snap_user_data.empty()) return std::filesystem::path(snap_user_data) / "config";

    std::string xdg = get_env_str("XDG_CONFIG_HOME");
    if (!xdg.empty()) return std::filesystem::path(xdg) / "opencast";

    return home_dir() / ".config" / "opencast";
}

std::filesystem::path cache_dir() {
    std::string override_dir = get_env_str("OPENCAST_CACHE_DIR");
    if (!override_dir.empty()) return override_dir;

    std::string snap_common = get_env_str("SNAP_USER_COMMON");
    if (!snap_common.empty()) return std::filesystem::path(snap_common) / "cache";

    std::string xdg = get_env_str("XDG_CACHE_HOME");
    if (!xdg.empty()) return std::filesystem::path(xdg) / "opencast";

    return home_dir() / ".cache" / "opencast";
}

std::filesystem::path data_dir() {
    std::string override_dir = get_env_str("OPENCAST_DATA_DIR");
    if (!override_dir.empty()) return override_dir;

    std::string snap_common = get_env_str("SNAP_USER_COMMON");
    if (!snap_common.empty()) return std::filesystem::path(snap_common) / "data";

    std::string xdg = get_env_str("XDG_DATA_HOME");
    if (!xdg.empty()) return std::filesystem::path(xdg) / "opencast";

    return home_dir() / ".local" / "share" / "opencast";
}

std::filesystem::path models_dir() {
    std::string override_dir = get_env_str("OPENCAST_MODEL_DIR");
    if (!override_dir.empty()) return override_dir;

    std::string snap_common = get_env_str("SNAP_USER_COMMON");
    if (!snap_common.empty()) return std::filesystem::path(snap_common) / "models";

    return cache_dir() / "models";
}

std::filesystem::path cuda_runtime_dir() {
    std::string override_dir = get_env_str("OPENCAST_CUDA_RUNTIME_DIR");
    if (!override_dir.empty()) return override_dir;

    return data_dir() / "runtime" / "cuda";
}

std::filesystem::path default_config_path() {
    return config_dir() / "config.json";
}

} // namespace paths

const char* bg_mode_name(BgMode mode) {
    switch (mode) {
        case BgMode::Off:     return "Off";
        case BgMode::Blur:    return "Blur";
        case BgMode::Replace: return "Replace";
        case BgMode::Remove:  return "Remove";
    }
    return "Off";
}

const char* perf_preset_name(PerfPreset preset) {
    switch (preset) {
        case PerfPreset::Ultra:       return "Ultra";
        case PerfPreset::Quality:     return "Quality";
        case PerfPreset::Balanced:    return "Balanced";
        case PerfPreset::Performance: return "Performance";
        case PerfPreset::CpuBalanced: return "CpuBalanced";
        case PerfPreset::CpuLight:    return "CpuLight";
    }
    return "Balanced";
}

const char* provider_pref_name(ProviderPref pref) {
    switch (pref) {
        case ProviderPref::Auto:     return "Auto";
        case ProviderPref::Cuda:     return "Cuda";
        case ProviderPref::TensorRt: return "TensorRt";
        case ProviderPref::Cpu:      return "Cpu";
    }
    return "Auto";
}

std::string serialize_config(const AppConfig& cfg) {
    json j;
    j["version"] = 1;
    j["audio"] = {
        {"mic_device", cfg.mic_device},
        {"speaker_device", cfg.speaker_device},
        {"mic_denoise_enabled", cfg.mic_denoise_enabled},
        {"mic_denoise_strength", cfg.mic_denoise_strength},
        {"mic_atten_lim_db", cfg.mic_atten_lim_db},
        {"speaker_denoise_enabled", cfg.speaker_denoise_enabled},
        {"speaker_denoise_strength", cfg.speaker_denoise_strength},
        {"voice_fx", {
            {"hpf_enabled", cfg.voice_fx.hpf_enabled},
            {"hpf_hz", cfg.voice_fx.hpf_hz},
            {"gate_enabled", cfg.voice_fx.gate_enabled},
            {"gate_threshold_db", cfg.voice_fx.gate_threshold_db},
            {"warmth", cfg.voice_fx.warmth},
            {"compressor_enabled", cfg.voice_fx.compressor_enabled},
            {"limiter_enabled", cfg.voice_fx.limiter_enabled},
            {"gain_db", cfg.voice_fx.gain_db},
        }},
    };
    j["video"] = {
        {"camera_device", cfg.camera_device},
        {"virtual_cam_device", cfg.virtual_cam_device},
        {"width", cfg.width},
        {"height", cfg.height},
        {"fps", cfg.fps},
        {"use_test_camera", cfg.use_test_camera},
        {"mirror", cfg.mirror},
        {"bg_mode", bg_mode_name(cfg.bg_mode)},
        {"bg_color_rgb", {cfg.bg_color_rgb[0], cfg.bg_color_rgb[1], cfg.bg_color_rgb[2]}},
        {"bg_image_path", cfg.bg_image_path},
        {"matting_model", cfg.matting_model},
        {"perf_preset", perf_preset_name(cfg.perf_preset)},
        {"blur_strength", cfg.blur_strength},
        {"edge_softness", cfg.edge_softness},
        {"edge_dilate", cfg.edge_dilate},
        {"alpha_threshold", cfg.alpha_threshold},
        {"temporal_smooth", cfg.temporal_smooth},
        {"auto_frame_enabled", cfg.auto_frame_enabled},
        {"auto_frame_zoom", cfg.auto_frame_zoom},
        {"auto_frame_speed", cfg.auto_frame_speed},
        {"relight_enabled", cfg.relight_enabled},
        {"relight_intensity", cfg.relight_intensity},
        {"enhance_enabled", cfg.enhance_enabled},
        {"lowlight_denoise", cfg.lowlight_denoise},
        {"skin_smooth", cfg.skin_smooth},
        {"face_enhance", cfg.face_enhance},
        {"sharpen", cfg.sharpen},
        {"vignette", cfg.vignette},
        {"eye_assist_enabled", cfg.eye_assist_enabled},
        {"eye_assist_intensity", cfg.eye_assist_intensity},
        {"preview_split_compare", cfg.preview_split_compare},
    };
    j["compute"] = {
        {"provider_pref", provider_pref_name(cfg.provider_pref)},
        {"gpu_index", cfg.gpu_index},
        {"maxine_sdk_dir", cfg.maxine_sdk_dir},
    };
    return j.dump(2);
}

bool deserialize_config(const std::string& json_text, AppConfig& out, std::string* err) {
    try {
        json j = json::parse(json_text);
        AppConfig cfg = out;

        if (j.contains("audio") && j["audio"].is_object()) {
            const auto& a = j["audio"];
            read_opt(a, "mic_device", cfg.mic_device);
            read_opt(a, "speaker_device", cfg.speaker_device);
            read_opt(a, "mic_denoise_enabled", cfg.mic_denoise_enabled);
            read_opt(a, "mic_denoise_strength", cfg.mic_denoise_strength);
            read_opt(a, "mic_atten_lim_db", cfg.mic_atten_lim_db);
            read_opt(a, "speaker_denoise_enabled", cfg.speaker_denoise_enabled);
            read_opt(a, "speaker_denoise_strength", cfg.speaker_denoise_strength);
            if (a.contains("voice_fx") && a["voice_fx"].is_object()) {
                const auto& v = a["voice_fx"];
                read_opt(v, "hpf_enabled", cfg.voice_fx.hpf_enabled);
                read_opt(v, "hpf_hz", cfg.voice_fx.hpf_hz);
                read_opt(v, "gate_enabled", cfg.voice_fx.gate_enabled);
                read_opt(v, "gate_threshold_db", cfg.voice_fx.gate_threshold_db);
                read_opt(v, "warmth", cfg.voice_fx.warmth);
                read_opt(v, "compressor_enabled", cfg.voice_fx.compressor_enabled);
                read_opt(v, "limiter_enabled", cfg.voice_fx.limiter_enabled);
                read_opt(v, "gain_db", cfg.voice_fx.gain_db);
            }
        }

        if (j.contains("video") && j["video"].is_object()) {
            const auto& v = j["video"];
            read_opt(v, "camera_device", cfg.camera_device);
            read_opt(v, "virtual_cam_device", cfg.virtual_cam_device);
            read_opt(v, "width", cfg.width);
            read_opt(v, "height", cfg.height);
            read_opt(v, "fps", cfg.fps);
            read_opt(v, "use_test_camera", cfg.use_test_camera);
            read_opt(v, "mirror", cfg.mirror);
            read_bg_mode(v, "bg_mode", cfg.bg_mode);
            if (v.contains("bg_color_rgb") && v["bg_color_rgb"].is_array() && v["bg_color_rgb"].size() == 3) {
                for (size_t i = 0; i < 3; ++i) {
                    int c = std::clamp(v["bg_color_rgb"][i].get<int>(), 0, 255);
                    cfg.bg_color_rgb[i] = static_cast<unsigned char>(c);
                }
            }
            read_opt(v, "bg_image_path", cfg.bg_image_path);
            read_opt(v, "matting_model", cfg.matting_model);
            read_perf_preset(v, "perf_preset", cfg.perf_preset);
            read_opt(v, "blur_strength", cfg.blur_strength);
            read_opt(v, "edge_softness", cfg.edge_softness);
            read_opt(v, "edge_dilate", cfg.edge_dilate);
            read_opt(v, "alpha_threshold", cfg.alpha_threshold);
            read_opt(v, "temporal_smooth", cfg.temporal_smooth);
            read_opt(v, "auto_frame_enabled", cfg.auto_frame_enabled);
            read_opt(v, "auto_frame_zoom", cfg.auto_frame_zoom);
            read_opt(v, "auto_frame_speed", cfg.auto_frame_speed);
            read_opt(v, "relight_enabled", cfg.relight_enabled);
            read_opt(v, "relight_intensity", cfg.relight_intensity);
            read_opt(v, "enhance_enabled", cfg.enhance_enabled);
            read_opt(v, "lowlight_denoise", cfg.lowlight_denoise);
            read_opt(v, "skin_smooth", cfg.skin_smooth);
            read_opt(v, "face_enhance", cfg.face_enhance);
            read_opt(v, "sharpen", cfg.sharpen);
            read_opt(v, "vignette", cfg.vignette);
            read_opt(v, "eye_assist_enabled", cfg.eye_assist_enabled);
            read_opt(v, "eye_assist_intensity", cfg.eye_assist_intensity);
            read_opt(v, "preview_split_compare", cfg.preview_split_compare);
        }

        if (j.contains("compute") && j["compute"].is_object()) {
            const auto& c = j["compute"];
            read_provider_pref(c, "provider_pref", cfg.provider_pref);
            read_opt(c, "gpu_index", cfg.gpu_index);
            read_opt(c, "maxine_sdk_dir", cfg.maxine_sdk_dir);
        }

        // Clamp key numeric ranges
        cfg.mic_denoise_strength = std::clamp(cfg.mic_denoise_strength, 0.0f, 1.0f);
        cfg.mic_atten_lim_db = std::clamp(cfg.mic_atten_lim_db, 0.0f, 100.0f);
        cfg.speaker_denoise_strength = std::clamp(cfg.speaker_denoise_strength, 0.0f, 1.0f);
        cfg.voice_fx.hpf_hz = std::clamp(cfg.voice_fx.hpf_hz, 20.0f, 400.0f);
        cfg.voice_fx.gate_threshold_db = std::clamp(cfg.voice_fx.gate_threshold_db, -80.0f, -10.0f);
        cfg.voice_fx.warmth = std::clamp(cfg.voice_fx.warmth, 0.0f, 1.0f);
        cfg.voice_fx.gain_db = std::clamp(cfg.voice_fx.gain_db, -18.0f, 18.0f);
        cfg.width = std::clamp(cfg.width, 320, 3840);
        cfg.height = std::clamp(cfg.height, 240, 2160);
        cfg.fps = std::clamp(cfg.fps, 10, 60);
        cfg.blur_strength = std::clamp(cfg.blur_strength, 0.0f, 1.0f);
        cfg.edge_softness = std::clamp(cfg.edge_softness, 0.0f, 1.0f);
        cfg.edge_dilate = std::clamp(cfg.edge_dilate, -6, 6);
        cfg.alpha_threshold = std::clamp(cfg.alpha_threshold, 0.05f, 0.95f);
        cfg.temporal_smooth = std::clamp(cfg.temporal_smooth, 0.0f, 0.95f);
        cfg.auto_frame_zoom = std::clamp(cfg.auto_frame_zoom, 1.05f, 2.5f);
        cfg.auto_frame_speed = std::clamp(cfg.auto_frame_speed, 0.02f, 0.6f);
        cfg.relight_intensity = std::clamp(cfg.relight_intensity, 0.0f, 1.0f);
        cfg.lowlight_denoise = std::clamp(cfg.lowlight_denoise, 0.0f, 1.0f);
        cfg.skin_smooth = std::clamp(cfg.skin_smooth, 0.0f, 1.0f);
        cfg.face_enhance = std::clamp(cfg.face_enhance, 0.0f, 1.0f);
        cfg.sharpen = std::clamp(cfg.sharpen, 0.0f, 1.0f);
        cfg.vignette = std::clamp(cfg.vignette, 0.0f, 1.0f);
        cfg.eye_assist_intensity = std::clamp(cfg.eye_assist_intensity, 0.0f, 1.0f);
        cfg.preview_split_compare = std::clamp(cfg.preview_split_compare, 0.0f, 1.0f);
        cfg.gpu_index = std::max(0, cfg.gpu_index);

        out = std::move(cfg);
        return true;
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
}

bool load_config(AppConfig& out, const std::filesystem::path& path) {
    auto target = path.empty() ? paths::default_config_path() : path;
    std::ifstream ifs(target);
    if (!ifs) {
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string err;
    if (!deserialize_config(oss.str(), out, &err)) {
        OC_LOG_WARN("config", "Failed to parse " + target.string() + ": " + err);
        return false;
    }
    OC_LOG_INFO("config", "Loaded config from " + target.string());
    return true;
}

bool save_config(const AppConfig& cfg, const std::filesystem::path& path) {
    auto target = path.empty() ? paths::default_config_path() : path;
    std::error_code ec;
    std::filesystem::create_directories(target.parent_path(), ec);
    if (ec) {
        OC_LOG_ERROR("config", "Failed to create config dir: " + ec.message());
        return false;
    }
    auto tmp = target;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) {
            OC_LOG_ERROR("config", "Failed to write " + tmp.string());
            return false;
        }
        ofs << serialize_config(cfg) << "\n";
        ofs.flush();
        if (!ofs) {
            return false;
        }
    }
    std::filesystem::rename(tmp, target, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        OC_LOG_ERROR("config", "Failed to commit config: " + ec.message());
        return false;
    }
    OC_LOG_INFO("config", "Saved config to " + target.string());
    return true;
}

} // namespace opencast
