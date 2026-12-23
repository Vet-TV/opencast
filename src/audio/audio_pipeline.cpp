#include "audio/audio_pipeline.hpp"
#include "audio/pulse_io.hpp"
#include "core/logger.hpp"
#include "core/model_registry.hpp"

#include <chrono>
#include <vector>

namespace opencast {

AudioPipeline::AudioPipeline() = default;

AudioPipeline::~AudioPipeline() {
    stop_all();
}

void AudioPipeline::update_config(const AppConfig& cfg) {
    std::lock_guard<std::mutex> lock(cfg_mutex_);
    cfg_ = cfg;
}

bool AudioPipeline::start_mic(std::string* err) {
    stop_mic();
    if (!PulseSimpleStream::is_library_available()) {
        std::string msg = "libpulse-simple.so.0 not available";
        {
            std::lock_guard<std::mutex> lk(status_mutex_);
            mic_status_ = msg;
        }
        if (err) *err = msg;
        return false;
    }

    std::string v_err;
    if (!virtual_audio_.ensure_virtual_mic(&v_err)) {
        std::lock_guard<std::mutex> lk(status_mutex_);
        mic_status_ = "Virtual mic error: " + v_err;
        if (err) *err = v_err;
        return false;
    }

    std::string src_dev;
    {
        std::lock_guard<std::mutex> lock(cfg_mutex_);
        src_dev = cfg_.mic_device;
    }

    mic_stop_.store(false);
    mic_running_.store(true);
    mic_thread_ = std::thread(&AudioPipeline::mic_worker, this, src_dev);
    return true;
}

void AudioPipeline::stop_mic() {
    mic_stop_.store(true);
    if (mic_thread_.joinable()) mic_thread_.join();
    mic_running_.store(false);
    virtual_audio_.destroy_virtual_mic();
    std::lock_guard<std::mutex> lk(status_mutex_);
    mic_status_ = "Stopped";
}

bool AudioPipeline::start_speakers(std::string* err) {
    stop_speakers();
    if (!PulseSimpleStream::is_library_available()) {
        std::string msg = "libpulse-simple.so.0 not available";
        {
            std::lock_guard<std::mutex> lk(status_mutex_);
            spk_status_ = msg;
        }
        if (err) *err = msg;
        return false;
    }

    std::string v_err;
    if (!virtual_audio_.ensure_virtual_speakers(&v_err)) {
        std::lock_guard<std::mutex> lk(status_mutex_);
        spk_status_ = "Virtual speakers error: " + v_err;
        if (err) *err = v_err;
        return false;
    }

    std::string dst_dev;
    {
        std::lock_guard<std::mutex> lock(cfg_mutex_);
        dst_dev = cfg_.speaker_device;
    }

    spk_stop_.store(false);
    spk_running_.store(true);
    spk_thread_ = std::thread(&AudioPipeline::spk_worker, this, dst_dev);
    return true;
}

void AudioPipeline::stop_speakers() {
    spk_stop_.store(true);
    if (spk_thread_.joinable()) spk_thread_.join();
    spk_running_.store(false);
    virtual_audio_.destroy_virtual_speakers();
    std::lock_guard<std::mutex> lk(status_mutex_);
    spk_status_ = "Stopped";
}

void AudioPipeline::stop_all() {
    stop_mic();
    stop_speakers();
}

void AudioPipeline::mic_worker(std::string src_device) {
    PulseSimpleStream in_stream;
    PulseSimpleStream out_stream;
    std::string err;

    if (!in_stream.open(PulseDir::Record, src_device, "OpenCast Mic Capture", 48000, 1, &err)) {
        std::lock_guard<std::mutex> lk(status_mutex_);
        mic_status_ = "Mic capture failed: " + err;
        mic_running_.store(false);
        return;
    }
    if (!out_stream.open(PulseDir::Playback, kVirtualMicSinkName, "OpenCast Mic Output", 48000, 1, &err)) {
        std::lock_guard<std::mutex> lk(status_mutex_);
        mic_status_ = "Virtual mic output failed: " + err;
        mic_running_.store(false);
        return;
    }

    DeepFilterEngine denoiser;
    if (const auto* spec = find_model_spec("deepfilternet3")) {
        auto path = model_local_path(*spec);
        if (verify_model_file(*spec, path)) {
            if (denoiser.init(path.string(), ProviderPref::Cpu, 0, &err)) {
                denoiser_loaded_.store(true);
                std::lock_guard<std::mutex> lk(status_mutex_);
                denoiser_provider_ = denoiser.active_provider();
            } else {
                OC_LOG_WARN("audio", "DeepFilterNet3 init failed: " + err);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lk(status_mutex_);
        mic_status_ = denoiser.is_initialized()
            ? "Active (DeepFilterNet3 " + denoiser.active_provider() + ")"
            : "Active (passthrough + VoiceFX — download DeepFilterNet3 for AI denoise)";
    }

    VoiceFxProcessor vfx;
    std::vector<float> buf(DeepFilterEngine::kHopSize, 0.0f);

    while (!mic_stop_.load()) {
        if (!in_stream.read_f32(buf.data(), buf.size(), &err)) {
            OC_LOG_WARN("audio", "Mic read error: " + err);
            break;
        }
        auto in_m = VoiceFxProcessor::compute_meters(buf.data(), buf.size());
        mic_in_rms_.store(in_m.rms_db);

        bool denoise_en = false;
        float strength = 0.85f;
        float atten = 100.0f;
        VoiceFxConfig vfx_cfg;
        {
            std::lock_guard<std::mutex> lock(cfg_mutex_);
            denoise_en = cfg_.mic_denoise_enabled;
            strength = cfg_.mic_denoise_strength;
            atten = cfg_.mic_atten_lim_db;
            vfx_cfg = cfg_.voice_fx;
        }

        if (denoise_en && denoiser.is_initialized()) {
            buf = denoiser.process(buf.data(), buf.size(), strength, atten);
            mic_lsnr_.store(denoiser.last_lsnr_db());
        }
        vfx.process_inplace(buf.data(), buf.size(), 48000.0f, vfx_cfg);

        auto out_m = VoiceFxProcessor::compute_meters(buf.data(), buf.size());
        mic_out_rms_.store(out_m.rms_db);
        mic_out_peak_.store(out_m.peak_db);

        if (!out_stream.write_f32(buf.data(), buf.size(), &err)) {
            OC_LOG_WARN("audio", "Virtual mic write error: " + err);
            break;
        }
    }

    mic_running_.store(false);
}

void AudioPipeline::spk_worker(std::string dst_device) {
    PulseSimpleStream in_stream;
    PulseSimpleStream out_stream;
    std::string err;

    std::string monitor = std::string(kVirtualSpkSinkName) + ".monitor";
    if (!in_stream.open(PulseDir::Record, monitor, "OpenCast Speaker Monitor", 48000, 1, &err)) {
        std::lock_guard<std::mutex> lk(status_mutex_);
        spk_status_ = "Speaker monitor failed: " + err;
        spk_running_.store(false);
        return;
    }
    if (!out_stream.open(PulseDir::Playback, dst_device, "OpenCast Speaker Output", 48000, 1, &err)) {
        std::lock_guard<std::mutex> lk(status_mutex_);
        spk_status_ = "Speaker playback failed: " + err;
        spk_running_.store(false);
        return;
    }

    DeepFilterEngine denoiser;
    if (const auto* spec = find_model_spec("deepfilternet3")) {
        auto path = model_local_path(*spec);
        if (verify_model_file(*spec, path)) {
            denoiser.init(path.string(), ProviderPref::Cpu, 0, &err);
        }
    }

    {
        std::lock_guard<std::mutex> lk(status_mutex_);
        spk_status_ = denoiser.is_initialized()
            ? "Active (DeepFilterNet3 " + denoiser.active_provider() + ")"
            : "Active (passthrough — download DeepFilterNet3 for AI denoise)";
    }

    std::vector<float> buf(DeepFilterEngine::kHopSize, 0.0f);
    while (!spk_stop_.load()) {
        if (!in_stream.read_f32(buf.data(), buf.size(), &err)) break;
        spk_in_rms_.store(VoiceFxProcessor::compute_meters(buf.data(), buf.size()).rms_db);

        bool denoise_en = false;
        float strength = 0.8f;
        {
            std::lock_guard<std::mutex> lock(cfg_mutex_);
            denoise_en = cfg_.speaker_denoise_enabled;
            strength = cfg_.speaker_denoise_strength;
        }
        if (denoise_en && denoiser.is_initialized()) {
            buf = denoiser.process(buf.data(), buf.size(), strength, 100.0f);
        }
        spk_out_rms_.store(VoiceFxProcessor::compute_meters(buf.data(), buf.size()).rms_db);
        if (!out_stream.write_f32(buf.data(), buf.size(), &err)) break;
    }
    spk_running_.store(false);
}

AudioTelemetry AudioPipeline::telemetry() const {
    AudioTelemetry t;
    t.mic_running = mic_running_.load();
    t.spk_running = spk_running_.load();
    t.denoiser_loaded = denoiser_loaded_.load();
    t.mic_in_rms_db = mic_in_rms_.load();
    t.mic_out_rms_db = mic_out_rms_.load();
    t.mic_out_peak_db = mic_out_peak_.load();
    t.mic_lsnr_db = mic_lsnr_.load();
    t.spk_in_rms_db = spk_in_rms_.load();
    t.spk_out_rms_db = spk_out_rms_.load();
    std::lock_guard<std::mutex> lk(status_mutex_);
    t.denoiser_provider = denoiser_provider_;
    t.mic_status = mic_status_;
    t.spk_status = spk_status_;
    return t;
}

} // namespace opencast
