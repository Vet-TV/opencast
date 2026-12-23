#pragma once

#include "core/config.hpp"

#include <atomic>
#include <cstddef>

namespace opencast {

struct AudioMeters {
    float rms_db = -96.0f;
    float peak_db = -96.0f;
};

class VoiceFxProcessor {
public:
    VoiceFxProcessor();

    void reset();
    void process_inplace(float* samples, size_t count, float sample_rate, const VoiceFxConfig& cfg);

    static AudioMeters compute_meters(const float* samples, size_t count);

private:
    struct Biquad {
        float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        float z1 = 0.0f, z2 = 0.0f;
        void reset() { z1 = z2 = 0.0f; }
        float process(float x) {
            float y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return y;
        }
    };

    Biquad hpf_;
    Biquad warmth_shelf_;
    float last_hpf_hz_ = -1.0f;
    float last_warmth_ = -1.0f;
    float last_sr_ = -1.0f;
    float gate_env_ = 1.0f;
    bool gate_open_ = true;
    float comp_env_ = 0.0f;
};

} // namespace opencast
