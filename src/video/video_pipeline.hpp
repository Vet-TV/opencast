#pragma once

#include "core/config.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace opencast {

struct VideoTelemetry {
    bool running = false;
    bool paused = false;
    bool using_test_cam = false;
    bool vcam_active = false;
    std::string active_provider = "None";
    std::string active_model;
    std::string status = "Stopped";
    std::string eye_status = "Disabled";
    float fps = 0.0f;
    float latency_ms = 0.0f;
    int width = 0;
    int height = 0;
    uint64_t frame_seq = 0;
};

class VideoPipeline {
public:
    VideoPipeline();
    ~VideoPipeline();

    VideoPipeline(const VideoPipeline&) = delete;
    VideoPipeline& operator=(const VideoPipeline&) = delete;

    void update_config(const AppConfig& cfg);
    void notify_models_changed();
    void set_paused(bool paused) { paused_.store(paused); }
    bool is_paused() const { return paused_.load(); }

    bool start(std::string* err = nullptr);
    void stop();

    // Copies the latest RGB preview frame if seq differs from last_seq.
    bool copy_latest_frame(std::vector<uint8_t>& rgb_out, int& out_w, int& out_h, uint64_t& last_seq) const;
    VideoTelemetry telemetry() const;

    // Runs a single deterministic frame pass (used by CLI --self-test & tests).
    static bool run_single_synthetic_frame(const AppConfig& cfg,
                                           std::vector<uint8_t>& rgb_out,
                                           int w, int h,
                                           std::string* provider_used = nullptr);

private:
    void worker();

    mutable std::mutex cfg_mutex_;
    AppConfig cfg_;
    std::atomic<uint64_t> model_gen_{0};

    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> running_{false};
    std::atomic<bool> paused_{false};
    std::thread worker_;

    mutable std::mutex frame_mutex_;
    std::vector<uint8_t> preview_rgb_;
    int preview_w_ = 0;
    int preview_h_ = 0;
    uint64_t frame_seq_ = 0;

    mutable std::mutex status_mutex_;
    VideoTelemetry telemetry_;
};

} // namespace opencast
