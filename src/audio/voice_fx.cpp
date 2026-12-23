#include "audio/voice_fx.hpp"

#include <algorithm>
#include <cmath>

namespace opencast {

namespace {
constexpr float kPi = 3.14159265358979323846f;

float db_to_lin(float db) {
    return std::pow(10.0f, db / 20.0f);
}

float lin_to_db(float lin) {
    if (lin <= 1e-5f) return -96.0f;
    return std::max(-96.0f, 20.0f * std::log10(lin));
}
} // namespace

VoiceFxProcessor::VoiceFxProcessor() = default;

void VoiceFxProcessor::reset() {
    hpf_.reset();
    warmth_shelf_.reset();
    gate_env_ = 1.0f;
    gate_open_ = true;
    comp_env_ = 0.0f;
}

void VoiceFxProcessor::process_inplace(float* samples, size_t count, float sample_rate, const VoiceFxConfig& cfg) {
    if (!samples || count == 0 || sample_rate <= 0.0f) return;

    if (cfg.hpf_hz != last_hpf_hz_ || sample_rate != last_sr_) {
        float fc = std::clamp(cfg.hpf_hz, 20.0f, 400.0f);
        float w0 = 2.0f * kPi * fc / sample_rate;
        float cosw = std::cos(w0);
        float alpha = std::sin(w0) / std::sqrt(2.0f);
        float a0 = 1.0f + alpha;
        hpf_.b0 = ((1.0f + cosw) * 0.5f) / a0;
        hpf_.b1 = -(1.0f + cosw) / a0;
        hpf_.b2 = ((1.0f + cosw) * 0.5f) / a0;
        hpf_.a1 = (-2.0f * cosw) / a0;
        hpf_.a2 = (1.0f - alpha) / a0;
        last_hpf_hz_ = cfg.hpf_hz;
    }

    if (cfg.warmth != last_warmth_ || sample_rate != last_sr_) {
        // Low-shelf around 180 Hz, +0..+6 dB
        float gain_db = std::clamp(cfg.warmth, 0.0f, 1.0f) * 6.0f;
        float A = std::pow(10.0f, gain_db / 40.0f);
        float w0 = 2.0f * kPi * 180.0f / sample_rate;
        float cosw = std::cos(w0);
        float sinw = std::sin(w0);
        float alpha = sinw * 0.5f * std::sqrt(2.0f);
        float sq = 2.0f * std::sqrt(A) * alpha;
        float a0 = (A + 1.0f) + (A - 1.0f) * cosw + sq;
        warmth_shelf_.b0 = (A * ((A + 1.0f) - (A - 1.0f) * cosw + sq)) / a0;
        warmth_shelf_.b1 = (2.0f * A * ((A - 1.0f) - (A + 1.0f) * cosw)) / a0;
        warmth_shelf_.b2 = (A * ((A + 1.0f) - (A - 1.0f) * cosw - sq)) / a0;
        warmth_shelf_.a1 = (-2.0f * ((A - 1.0f) + (A + 1.0f) * cosw)) / a0;
        warmth_shelf_.a2 = ((A + 1.0f) + (A - 1.0f) * cosw - sq) / a0;
        last_warmth_ = cfg.warmth;
    }
    last_sr_ = sample_rate;

    float open_thr = db_to_lin(cfg.gate_threshold_db);
    float close_thr = db_to_lin(cfg.gate_threshold_db - 4.0f); // 4 dB hysteresis
    float input_gain = db_to_lin(cfg.gain_db);
    float gate_atk = std::exp(-1.0f / (0.004f * sample_rate));
    float gate_rel = std::exp(-1.0f / (0.080f * sample_rate));
    float comp_atk = std::exp(-1.0f / (0.010f * sample_rate));
    float comp_rel = std::exp(-1.0f / (0.120f * sample_rate));

    for (size_t i = 0; i < count; ++i) {
        float x = samples[i];
        if (cfg.hpf_enabled) x = hpf_.process(x);
        if (cfg.warmth > 0.001f) x = warmth_shelf_.process(x);

        if (cfg.gate_enabled) {
            float ax = std::fabs(x);
            if (gate_open_) {
                if (ax < close_thr) gate_open_ = false;
            } else {
                if (ax > open_thr) gate_open_ = true;
            }
            float target = gate_open_ ? 1.0f : 0.05f;
            float coeff = (target > gate_env_) ? gate_atk : gate_rel;
            gate_env_ = coeff * gate_env_ + (1.0f - coeff) * target;
            x *= gate_env_;
        }

        if (cfg.compressor_enabled) {
            float ax = std::fabs(x);
            float coeff = (ax > comp_env_) ? comp_atk : comp_rel;
            comp_env_ = coeff * comp_env_ + (1.0f - coeff) * ax;
            float db = lin_to_db(comp_env_);
            float thr = -18.0f;
            float ratio = 3.5f;
            float knee = 6.0f;
            float gr_db = 0.0f;
            if (db > thr + knee * 0.5f) {
                gr_db = (thr - db) * (1.0f - 1.0f / ratio);
            } else if (db > thr - knee * 0.5f) {
                float d = db - thr + knee * 0.5f;
                gr_db = -(1.0f - 1.0f / ratio) * (d * d) / (2.0f * knee);
            }
            // Gentle +2.5 dB makeup gain
            x *= db_to_lin(gr_db + 2.5f);
        }

        x *= input_gain;

        if (cfg.limiter_enabled) {
            const float limit = 0.95f;
            float ax = std::fabs(x);
            if (ax > limit) {
                float excess = (ax - limit) / (1.0f - limit);
                float limited = limit + (1.0f - limit) * std::tanh(excess);
                x = std::copysign(limited, x);
            }
        }
        samples[i] = std::clamp(x, -1.0f, 1.0f);
    }
}

AudioMeters VoiceFxProcessor::compute_meters(const float* samples, size_t count) {
    AudioMeters m;
    if (!samples || count == 0) return m;
    double sum_sq = 0.0;
    float peak = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        float a = std::fabs(samples[i]);
        if (a > peak) peak = a;
        sum_sq += static_cast<double>(samples[i]) * static_cast<double>(samples[i]);
    }
    float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count)));
    m.rms_db = lin_to_db(rms);
    m.peak_db = lin_to_db(peak);
    return m;
}

} // namespace opencast
