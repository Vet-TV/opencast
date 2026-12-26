#pragma once

#include "audio/deepfilter_engine.hpp"
#include "audio/virtual_audio.hpp"
#include "audio/voice_fx.hpp"
#include "core/config.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <thread>

namespace opencast {

struct AudioTelemetry {
    bool mic_running = false;
    bool spk_running = false;
    bool denoiser_loaded = false;
    std::string denoiser_provider;
    std::string mic_status;
    std::string spk_status;
    float mic_in_rms_db = -96.0f;
    float mic_out_rms_db = -96.0f;
    float mic_out_peak_db = -96.0f;
    float mic_lsnr_db = 0.0f;
    float spk_in_rms_db = -96.0f;
    float spk_out_rms_db = -96.0f;
};

class AudioPipeline {
public:
    AudioPipeline();
    ~AudioPipeline();

    AudioPipeline(const AudioPipeline&) = delete;
    AudioPipeline& operator=(const AudioPipeline&) = delete;

    void update_config(const AppConfig& cfg);
    void notify_models_changed();
    bool start_mic(std::string* err = nullptr);
    void stop_mic();
    bool start_speakers(std::string* err = nullptr);
    void stop_speakers();
    void stop_all();

    AudioTelemetry telemetry() const;
    VirtualAudioStatus virtual_status() const { return virtual_audio_.status(); }

private:
    void mic_worker(std::string src_device);
    void spk_worker(std::string dst_device);

    mutable std::mutex cfg_mutex_;
    AppConfig cfg_;
    VirtualAudioManager virtual_audio_;
    std::atomic<uint64_t> model_gen_{0};

    std::atomic<bool> mic_stop_{false};
    std::atomic<bool> mic_running_{false};
    std::thread mic_thread_;

    std::atomic<bool> spk_stop_{false};
    std::atomic<bool> spk_running_{false};
    std::thread spk_thread_;

    std::atomic<bool> denoiser_loaded_{false};
    std::atomic<float> mic_in_rms_{-96.0f};
    std::atomic<float> mic_out_rms_{-96.0f};
    std::atomic<float> mic_out_peak_{-96.0f};
    std::atomic<float> mic_lsnr_{0.0f};
    std::atomic<float> spk_in_rms_{-96.0f};
    std::atomic<float> spk_out_rms_{-96.0f};

    mutable std::mutex status_mutex_;
    std::string denoiser_provider_;
    std::string mic_status_ = "Stopped";
    std::string spk_status_ = "Stopped";
};

} // namespace opencast
