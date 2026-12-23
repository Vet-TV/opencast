#pragma once

#include "core/config.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace opencast {

struct OrtSessionHandle;

struct FaceDetection {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float score = 0.0f;
    // 5 landmarks in original image pixel coords: right_eye, left_eye, nose, mouth_right, mouth_left
    std::array<std::array<float, 2>, 5> kps{};
};

class FaceTracker {
public:
    FaceTracker();
    ~FaceTracker();

    FaceTracker(const FaceTracker&) = delete;
    FaceTracker& operator=(const FaceTracker&) = delete;

    bool init(const std::string& model_path, ProviderPref pref, int gpu_index, std::string* err = nullptr);
    bool is_initialized() const { return initialized_; }
    std::string active_provider() const { return active_provider_; }

    // Runs YuNet inference and returns detected faces sorted by score descending.
    std::vector<FaceDetection> detect(const uint8_t* rgb, int width, int height, float score_thresh = 0.55f);

    // Smooth EMA auto-framing crop/zoom around primary face.
    void apply_auto_frame(std::vector<uint8_t>& rgb, int width, int height,
                          const FaceDetection* face, float zoom, float speed);

    // Adaptive face relighting guided by background luminance vs face ROI.
    void apply_relight(std::vector<uint8_t>& rgb, int width, int height,
                       const FaceDetection* face, const float* alpha, float intensity);

    // Low-light temporal denoise, face-ROI skin smoothing, enhance, sharpen, vignette, eye assist.
    void apply_enhancements(std::vector<uint8_t>& rgb, int width, int height,
                            const FaceDetection* face, const AppConfig& cfg);

    std::string eye_status() const { return eye_status_; }

private:
    bool initialized_ = false;
    std::string active_provider_;
    OrtSessionHandle* handle_ = nullptr;
    int input_w_ = 320;
    int input_h_ = 320;

    // Auto-frame EMA state
    bool af_init_ = false;
    float af_cx_ = 0.5f;
    float af_cy_ = 0.5f;
    float af_zoom_ = 1.0f;

    // Temporal denoise state
    std::vector<uint8_t> prev_frame_;
    std::string eye_status_ = "Disabled";
};

} // namespace opencast
