#pragma once

#include "core/config.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace opencast {

struct OrtSessionHandle;

class MattingEngine {
public:
    MattingEngine();
    ~MattingEngine();

    MattingEngine(const MattingEngine&) = delete;
    MattingEngine& operator=(const MattingEngine&) = delete;

    bool init(const std::string& model_id,
              const std::string& model_path,
              ProviderPref pref,
              int gpu_index,
              std::string* err = nullptr);

    void reset_state();
    bool is_initialized() const { return initialized_; }
    std::string model_id() const { return model_id_; }
    std::string active_provider() const { return active_provider_; }

    // Outputs float alpha mask [0..1] at frame width x height.
    bool infer_alpha(const uint8_t* rgb, int width, int height,
                     PerfPreset preset, std::vector<float>& alpha_out, std::string* err = nullptr);

private:
    bool infer_rvm(const uint8_t* rgb, int width, int height, float downsample, std::vector<float>& alpha_out);
    bool infer_single_frame(const uint8_t* rgb, int width, int height, std::vector<float>& alpha_out);

    bool initialized_ = false;
    bool is_rvm_ = false;
    std::string model_id_;
    std::string active_provider_;
    OrtSessionHandle* handle_ = nullptr;

    // RVM recurrent states (r1..r4)
    std::vector<float> r_data_[4];
    std::vector<int64_t> r_shape_[4];
    uint64_t frame_counter_ = 0;
    std::vector<float> cached_alpha_;
    int cached_w_ = 0;
    int cached_h_ = 0;
};

} // namespace opencast
