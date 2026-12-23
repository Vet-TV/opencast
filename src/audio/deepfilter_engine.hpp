#pragma once

#include "core/config.hpp"

#include <array>
#include <string>
#include <vector>

namespace opencast {

struct OrtSessionHandle;

class DeepFilterEngine {
public:
    static constexpr size_t kSampleRate = 48000;
    static constexpr size_t kHopSize = 480;       // 10 ms @ 48 kHz
    static constexpr size_t kStateSize = 45304;
    static constexpr size_t kModelDelayHops = 3;  // 30 ms lookahead inside graph

    DeepFilterEngine();
    ~DeepFilterEngine();

    DeepFilterEngine(const DeepFilterEngine&) = delete;
    DeepFilterEngine& operator=(const DeepFilterEngine&) = delete;

    bool init(const std::string& model_path,
              ProviderPref pref = ProviderPref::Cpu,
              int gpu_index = 0,
              std::string* err = nullptr);

    void reset();
    bool is_initialized() const { return initialized_; }
    std::string active_provider() const { return active_provider_; }
    float last_lsnr_db() const { return last_lsnr_db_; }

    // Processes mono 48 kHz float32 audio, returning exactly `count` samples.
    // Echo-free wet/dry blending aligns dry audio by kModelDelayHops (30 ms).
    std::vector<float> process(const float* samples,
                               size_t count,
                               float strength,
                               float atten_lim_db = 100.0f);

private:
    bool initialized_ = false;
    std::string active_provider_;
    OrtSessionHandle* handle_ = nullptr;

    std::string in_frame_name_ = "input_frame";
    std::string in_state_name_ = "states";
    std::string in_atten_name_ = "atten_lim_db";
    bool atten_is_1d_ = false;

    std::vector<float> state_;
    std::vector<float> in_buf_;
    std::vector<float> out_buf_;
    std::array<std::array<float, kHopSize>, kModelDelayHops> dry_hist_{};
    size_t dry_pos_ = 0;
    float last_lsnr_db_ = 0.0f;
};

} // namespace opencast
