#include "core/config.hpp"
#include "core/gpu_probe.hpp"
#include "core/logger.hpp"
#include "core/maxine_plugin.hpp"
#include "core/model_registry.hpp"
#include "core/ort_loader.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
        return 1; \
    } \
} while (0)

int main() {
    using namespace opencast;
    std::cout << "[test_core] Starting core checks...\n";

    // 1. Config JSON roundtrip
    AppConfig cfg;
    cfg.mic_denoise_strength = 0.62f;
    cfg.mic_atten_lim_db = 45.0f;
    cfg.voice_fx.warmth = 0.35f;
    cfg.voice_fx.compressor_enabled = true;
    cfg.bg_mode = BgMode::Replace;
    cfg.bg_color_rgb = {12, 200, 34};
    cfg.matting_model = "birefnet";
    cfg.perf_preset = PerfPreset::Quality;
    cfg.provider_pref = ProviderPref::Cpu;
    cfg.auto_frame_enabled = true;
    cfg.relight_enabled = true;

    std::string text = serialize_config(cfg);
    AppConfig decoded;
    std::string err;
    CHECK(deserialize_config(text, decoded, &err));
    CHECK(std::abs(decoded.mic_denoise_strength - 0.62f) < 1e-4f);
    CHECK(std::abs(decoded.mic_atten_lim_db - 45.0f) < 1e-4f);
    CHECK(decoded.voice_fx.compressor_enabled == true);
    CHECK(decoded.bg_mode == BgMode::Replace);
    CHECK(decoded.bg_color_rgb[1] == 200);
    CHECK(decoded.matting_model == "birefnet");
    CHECK(decoded.perf_preset == PerfPreset::Quality);
    CHECK(decoded.provider_pref == ProviderPref::Cpu);
    CHECK(decoded.auto_frame_enabled == true);
    CHECK(decoded.relight_enabled == true);

    // Clamp check
    CHECK(deserialize_config(R"({"audio":{"mic_denoise_strength":9.5},"video":{"width":99999}})", decoded));
    CHECK(decoded.mic_denoise_strength == 1.0f);
    CHECK(decoded.width == 3840);
    std::cout << "[test_core] Config roundtrip & clamping OK\n";

    // 2. System probe
    auto p = probe_system();
    CHECK(!p.arch.empty());
    CHECK(!p.os_pretty.empty());
    CHECK(p.ort_lib_found);
    std::string json_out = format_system_probe_json(p);
    CHECK(json_out.find("\"version\"") != std::string::npos);
    std::cout << "[test_core] System probe OK (ORT=" << p.ort_lib_path << ")\n";

    // 3. ORT dynamic loader
    if (!OrtLoader::instance().ensure_loaded(&err)) {
        std::cerr << "[test_core] ORT load error: " << err << "\n";
        return 1;
    }
    CHECK(OrtLoader::instance().is_loaded());
    CHECK(!OrtLoader::instance().loaded_path().empty());
    std::cout << "[test_core] ORT loaded OK (" << OrtLoader::instance().loaded_path() << ")\n";

    // 4. Model registry & SHA-256 verification (valid + corrupt rejection)
    CHECK(find_model_spec("deepfilternet3") != nullptr);
    CHECK(find_model_spec("yunet") != nullptr);
    CHECK(find_model_spec("nonexistent_model") == nullptr);

    auto tmp_file = std::filesystem::temp_directory_path() / "opencast_sha_test.bin";
    {
        std::ofstream ofs(tmp_file, std::ios::binary);
        ofs << "abc";
    }
    std::string digest = sha256_file(tmp_file);
    CHECK(digest == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(!verify_model_file(*find_model_spec("yunet"), tmp_file));
    std::filesystem::remove(tmp_file);
    std::cout << "[test_core] SHA-256 verification & corrupt rejection OK\n";

    // 5. Maxine probe (empty path shouldn't fail or crash)
    auto mx = probe_maxine_sdk("");
    CHECK(!mx.configured);
    std::cout << "[test_core] Maxine probe OK\n";

    std::cout << "[test_core] PASS\n";
    return 0;
}
