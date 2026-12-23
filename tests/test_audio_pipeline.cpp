#include "audio/deepfilter_engine.hpp"
#include "audio/voice_fx.hpp"
#include "core/model_registry.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
        return 1; \
    } \
} while (0)

namespace {
float rms(const std::vector<float>& v, size_t start = 0) {
    if (start >= v.size()) return 0.0f;
    double sum = 0.0;
    for (size_t i = start; i < v.size(); ++i) sum += static_cast<double>(v[i]) * v[i];
    return static_cast<float>(std::sqrt(sum / static_cast<double>(v.size() - start)));
}
} // namespace

int main() {
    using namespace opencast;
    std::cout << "[test_audio_pipeline] Starting audio tests...\n";

    // 1. VoiceFX HPF / Gate / Limiter
    VoiceFxProcessor vfx;
    VoiceFxConfig vcfg;
    vcfg.hpf_enabled = true;
    vcfg.hpf_hz = 120.0f;
    vcfg.gate_enabled = false;
    vcfg.limiter_enabled = true;
    vcfg.gain_db = 0.0f;

    std::vector<float> low_hum(4800, 0.0f);
    for (size_t i = 0; i < low_hum.size(); ++i) {
        low_hum[i] = 0.5f * std::sin(2.0f * 3.14159265f * 30.0f * static_cast<float>(i) / 48000.0f);
    }
    float before_hum = rms(low_hum, 1200);
    vfx.process_inplace(low_hum.data(), low_hum.size(), 48000.0f, vcfg);
    float after_hum = rms(low_hum, 1200);
    CHECK(after_hum < before_hum * 0.25f);

    // Limiter check
    std::vector<float> loud(480, 1.0f);
    vcfg.gain_db = 12.0f;
    vcfg.hpf_enabled = false;
    vfx.process_inplace(loud.data(), loud.size(), 48000.0f, vcfg);
    for (float s : loud) {
        CHECK(std::isfinite(s));
        CHECK(std::fabs(s) <= 1.0f);
    }

    // Noise gate check on near-silence
    vfx.reset();
    vcfg.gain_db = 0.0f;
    vcfg.gate_enabled = true;
    vcfg.gate_threshold_db = -30.0f;
    std::vector<float> quiet(9600, 0.002f);
    vfx.process_inplace(quiet.data(), quiet.size(), 48000.0f, vcfg);
    CHECK(std::fabs(quiet.back()) < 0.0005f);
    std::cout << "[test_audio_pipeline] VoiceFX HPF/Gate/Limiter OK (30Hz hum "
              << before_hum << " -> " << after_hum << ")\n";

    // 2. Real DeepFilterNet3 ONNX streaming inference
    std::filesystem::path model_path;
    std::string err;
    if (!download_model("deepfilternet3", &model_path, &err)) {
        std::cerr << "[test_audio_pipeline] download_model failed: " << err << "\n";
        return 1;
    }
    std::cout << "[test_audio_pipeline] Verified DeepFilterNet3 at " << model_path.string() << "\n";

    DeepFilterEngine dfn;
    if (!dfn.init(model_path.string(), ProviderPref::Cpu, 0, &err)) {
        std::cerr << "[test_audio_pipeline] dfn.init failed: " << err << "\n";
        return 1;
    }
    CHECK(dfn.is_initialized());

    // Generate 1.0 second of pure white noise @ 48kHz — denoiser must significantly attenuate it.
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.18f, 0.18f);
    std::vector<float> noise(48000);
    for (auto& s : noise) s = dist(rng);

    // Feed across varied chunk sizes (256, 480, 1024) to test ring buffering.
    const size_t chunks[] = {256, 480, 1024};
    std::vector<float> out_noise;
    out_noise.reserve(noise.size());
    size_t pos = 0;
    size_t ci = 0;
    while (pos < noise.size()) {
        size_t n = std::min(chunks[ci % 3], noise.size() - pos);
        ++ci;
        auto out = dfn.process(noise.data() + pos, n, 1.0f, 100.0f);
        CHECK(out.size() == n);
        for (float s : out) CHECK(std::isfinite(s));
        out_noise.insert(out_noise.end(), out.begin(), out.end());
        pos += n;
    }

    float in_rms = rms(noise, 9600);
    float out_rms = rms(out_noise, 9600);
    std::cout << "[test_audio_pipeline] DeepFilterNet3 white noise RMS: "
              << in_rms << " -> " << out_rms << " (LSNR=" << dfn.last_lsnr_db() << " dB)\n";
    CHECK(out_rms < in_rms * 0.5f);

    // Test dry/wet 0.0 strength preserves delayed signal energy (3-hop blend path)
    dfn.reset();
    std::vector<float> tone(4800, 0.0f);
    for (size_t i = 0; i < tone.size(); ++i) {
        tone[i] = 0.4f * std::sin(2.0f * 3.14159265f * 500.0f * static_cast<float>(i) / 48000.0f);
    }
    auto dry_out = dfn.process(tone.data(), tone.size(), 0.0f, 100.0f);
    CHECK(dry_out.size() == tone.size());
    float dry_rms = rms(dry_out, 2400);
    CHECK(dry_rms > 0.2f);
    std::cout << "[test_audio_pipeline] 3-hop dry/wet blend OK (dry RMS=" << dry_rms << ")\n";

    std::cout << "[test_audio_pipeline] PASS\n";
    return 0;
}
