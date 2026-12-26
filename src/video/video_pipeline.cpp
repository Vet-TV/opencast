#include "video/video_pipeline.hpp"
#include "video/face_tracker.hpp"
#include "video/image_ops.hpp"
#include "video/matting_engine.hpp"
#include "video/v4l2_device.hpp"
#include "core/logger.hpp"
#include "core/model_registry.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>

namespace opencast {

VideoPipeline::VideoPipeline() = default;

VideoPipeline::~VideoPipeline() {
    stop();
}

void VideoPipeline::update_config(const AppConfig& cfg) {
    std::lock_guard<std::mutex> lock(cfg_mutex_);
    cfg_ = cfg;
}

void VideoPipeline::notify_models_changed() {
    model_gen_.fetch_add(1);
}

bool VideoPipeline::start(std::string* err) {
    stop();
    stop_flag_.store(false);
    running_.store(true);
    worker_ = std::thread(&VideoPipeline::worker, this);
    (void)err;
    return true;
}

void VideoPipeline::stop() {
    stop_flag_.store(true);
    if (worker_.joinable()) worker_.join();
    running_.store(false);
    std::lock_guard<std::mutex> lk(status_mutex_);
    telemetry_.running = false;
    telemetry_.vcam_active = false;
    telemetry_.status = "Stopped";
}

bool VideoPipeline::copy_latest_frame(std::vector<uint8_t>& rgb_out, int& out_w, int& out_h, uint64_t& last_seq) const {
    std::lock_guard<std::mutex> lock(frame_mutex_);
    if (preview_rgb_.empty() || frame_seq_ == last_seq) return false;
    rgb_out = preview_rgb_;
    out_w = preview_w_;
    out_h = preview_h_;
    last_seq = frame_seq_;
    return true;
}

VideoTelemetry VideoPipeline::telemetry() const {
    std::lock_guard<std::mutex> lk(status_mutex_);
    VideoTelemetry t = telemetry_;
    t.paused = paused_.load();
    t.running = running_.load();
    return t;
}

bool VideoPipeline::run_single_synthetic_frame(const AppConfig& cfg,
                                               std::vector<uint8_t>& rgb_out,
                                               int w, int h,
                                               std::string* provider_used) {
    std::vector<uint8_t> orig;
    img::generate_test_frame(orig, w, h, 0.5);
    rgb_out = orig;

    std::vector<float> alpha;
    std::vector<float> prev_alpha;
    std::string ep = "CPU (Fallback)";

    if (cfg.bg_mode != BgMode::Off) {
        MattingEngine mat;
        if (const auto* spec = find_model_spec(cfg.matting_model)) {
            auto path = model_local_path(*spec);
            if (verify_model_file(*spec, path) && mat.init(spec->id, path.string(), cfg.provider_pref, cfg.gpu_index)) {
                mat.infer_alpha(orig.data(), w, h, cfg.perf_preset, alpha);
                ep = mat.active_provider();
            }
        }
        if (alpha.empty()) {
            // Simple centered oval mask for model-free self-test
            alpha.resize(static_cast<size_t>(w) * h);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    float dx = (x - w * 0.5f) / (w * 0.22f);
                    float dy = (y - h * 0.58f) / (h * 0.45f);
                    alpha[y * w + x] = (dx * dx + dy * dy < 1.0f) ? 1.0f : 0.0f;
                }
            }
        }
        img::refine_alpha(alpha, w, h, prev_alpha, cfg.alpha_threshold, cfg.edge_softness, cfg.edge_dilate, 0.0f);
        img::composite_background(orig.data(), alpha.data(), w, h, cfg.bg_mode, cfg.blur_strength,
                                  cfg.bg_color_rgb, nullptr, rgb_out);
    }

    FaceTracker ft;
    if (const auto* fspec = find_model_spec("yunet")) {
        auto fp = model_local_path(*fspec);
        if (verify_model_file(*fspec, fp) && ft.init(fp.string(), cfg.provider_pref, cfg.gpu_index)) {
            auto dets = ft.detect(rgb_out.data(), w, h);
            const FaceDetection* primary = dets.empty() ? nullptr : &dets[0];
            if (cfg.relight_enabled) ft.apply_relight(rgb_out, w, h, primary, alpha.empty() ? nullptr : alpha.data(), cfg.relight_intensity);
            if (cfg.enhance_enabled || cfg.eye_assist_enabled) ft.apply_enhancements(rgb_out, w, h, primary, cfg);
            if (cfg.auto_frame_enabled) ft.apply_auto_frame(rgb_out, w, h, primary, cfg.auto_frame_zoom, cfg.auto_frame_speed);
            ep = ft.active_provider();
        }
    }

    if (provider_used) *provider_used = ep;
    return rgb_out.size() == static_cast<size_t>(w) * h * 3;
}

void VideoPipeline::worker() {
    using clock = std::chrono::steady_clock;
    auto start_time = clock::now();

    V4L2Capture cap;
    V4L2VirtualOut vcam;
    MattingEngine matting;
    FaceTracker tracker;

    std::string active_cam;
    int active_w = 0, active_h = 0, active_fps = 0;
    std::string active_vcam;
    std::string mat_tried_id;
    ProviderPref loaded_pref = ProviderPref::Auto;
    int loaded_gpu = 0;
    uint64_t mat_attempt_gen = UINT64_MAX;
    uint64_t yunet_attempt_gen = UINT64_MAX;
    ProviderPref yunet_pref = ProviderPref::Auto;
    int yunet_gpu = 0;
    std::string loaded_bg_path;
    std::vector<uint8_t> bg_rgb;
    int bg_w = 0, bg_h = 0;
    std::vector<float> prev_alpha;

    FaceDetection last_face{};
    bool had_face = false;

    auto last_fps_ts = clock::now();
    int fps_frames = 0;
    float cur_fps = 0.0f;
    uint64_t frame_num = 0;

    while (!stop_flag_.load()) {
        if (paused_.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }

        AppConfig cfg;
        {
            std::lock_guard<std::mutex> lock(cfg_mutex_);
            cfg = cfg_;
        }
        uint64_t cur_gen = model_gen_.load();

        auto t0 = clock::now();

        // Capture source: physical V4L2 or synthetic studio test camera
        std::vector<uint8_t> orig_rgb;
        int w = cfg.width;
        int h = cfg.height;
        bool using_test = cfg.use_test_camera;
        std::string status_msg;

        if (using_test) {
            if (cap.is_open()) {
                cap.close();
                active_cam.clear();
            }
        } else {
            if (cfg.camera_device.empty()) {
                auto cams = list_physical_cameras();
                if (!cams.empty()) cfg.camera_device = cams[0].path;
            }
            if (cfg.camera_device.empty()) {
                if (cap.is_open()) {
                    cap.close();
                    active_cam.clear();
                }
                using_test = true;
                status_msg = "No webcam found — showing Test Camera";
            } else {
                bool need_reopen = !cap.is_open() || active_cam != cfg.camera_device ||
                                   active_w != cfg.width || active_h != cfg.height || active_fps != cfg.fps;
                if (need_reopen) {
                    cap.close();
                    std::string err;
                    if (!cap.open(cfg.camera_device, cfg.width, cfg.height, cfg.fps, &err)) {
                        active_cam.clear();
                        using_test = true;
                        status_msg = "Camera open failed (" + err + ") — Test Camera";
                    } else {
                        active_cam = cfg.camera_device;
                        active_w = cfg.width;
                        active_h = cfg.height;
                        active_fps = cfg.fps;
                    }
                }
                if (!using_test) {
                    std::string err;
                    if (!cap.grab_rgb(orig_rgb, w, h, &err)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(15));
                        continue;
                    }
                }
            }
        }

        if (using_test) {
            double elapsed = std::chrono::duration<double>(clock::now() - start_time).count();
            img::generate_test_frame(orig_rgb, w, h, elapsed);
            if (status_msg.empty()) status_msg = "Synthetic Studio Test Camera";
        } else {
            status_msg = "Capturing " + active_cam;
        }

        if (cfg.mirror) {
            img::mirror_rgb_inplace(orig_rgb.data(), w, h);
        }

        std::vector<uint8_t> proc_rgb = orig_rgb;
        std::string provider = "None";

        // Load/switch matting model only when config or model generation changes
        std::vector<float> alpha;
        if (cfg.bg_mode != BgMode::Off) {
            bool mat_cfg_changed = (mat_tried_id != cfg.matting_model ||
                                    loaded_pref != cfg.provider_pref ||
                                    loaded_gpu != cfg.gpu_index);
            bool mat_gen_changed = (!matting.is_initialized() && mat_attempt_gen != cur_gen);
            if (mat_cfg_changed || mat_gen_changed) {
                mat_tried_id = cfg.matting_model;
                loaded_pref = cfg.provider_pref;
                loaded_gpu = cfg.gpu_index;
                mat_attempt_gen = cur_gen;
                prev_alpha.clear();
                if (const auto* spec = find_model_spec(cfg.matting_model)) {
                    auto p = model_local_path(*spec);
                    std::string err;
                    if (verify_model_file(*spec, p)) {
                        if (!matting.init(spec->id, p.string(), cfg.provider_pref, cfg.gpu_index, &err)) {
                            OC_LOG_WARN("video", "Matting init failed: " + err);
                        }
                    }
                }
            }
            if (matting.is_initialized()) {
                matting.infer_alpha(orig_rgb.data(), w, h, cfg.perf_preset, alpha);
                provider = matting.active_provider();
            } else {
                status_msg += " (download " + cfg.matting_model + " for AI cutout)";
            }

            if (cfg.bg_mode == BgMode::Replace && !cfg.bg_image_path.empty()) {
                if (loaded_bg_path != cfg.bg_image_path || bg_w != w || bg_h != h) {
                    if (img::load_background_cover(cfg.bg_image_path, w, h, bg_rgb)) {
                        loaded_bg_path = cfg.bg_image_path;
                        bg_w = w;
                        bg_h = h;
                    } else {
                        bg_rgb.clear();
                    }
                }
            }

            if (!alpha.empty()) {
                img::refine_alpha(alpha, w, h, prev_alpha,
                                  cfg.alpha_threshold, cfg.edge_softness,
                                  cfg.edge_dilate, cfg.temporal_smooth);
                img::composite_background(orig_rgb.data(), alpha.data(), w, h,
                                          cfg.bg_mode, cfg.blur_strength, cfg.bg_color_rgb,
                                          bg_rgb.empty() ? nullptr : bg_rgb.data(), proc_rgb);
            }
        }

        // Face tracker (YuNet) for Auto-Frame, Relighting, Enhancement, Eye Assist
        bool need_face = cfg.auto_frame_enabled || cfg.relight_enabled ||
                         cfg.enhance_enabled || cfg.eye_assist_enabled;
        if (need_face) {
            bool yunet_cfg_changed = (yunet_pref != cfg.provider_pref || yunet_gpu != cfg.gpu_index);
            bool yunet_gen_changed = (!tracker.is_initialized() && yunet_attempt_gen != cur_gen);
            if (yunet_cfg_changed || yunet_gen_changed) {
                yunet_pref = cfg.provider_pref;
                yunet_gpu = cfg.gpu_index;
                yunet_attempt_gen = cur_gen;
                had_face = false;
                if (const auto* fspec = find_model_spec("yunet")) {
                    auto fp = model_local_path(*fspec);
                    if (verify_model_file(*fspec, fp)) {
                        tracker.init(fp.string(), cfg.provider_pref, cfg.gpu_index);
                    }
                }
            }
        }
        FaceDetection primary_face;
        const FaceDetection* face_ptr = nullptr;
        if (need_face && tracker.is_initialized()) {
            // Detect every 2nd frame for low CPU overhead
            if (frame_num % 2 == 0) {
                auto dets = tracker.detect(orig_rgb.data(), w, h);
                had_face = !dets.empty();
                if (had_face) last_face = dets[0];
            }
            if (had_face) {
                primary_face = last_face;
                face_ptr = &primary_face;
            }
            if (provider == "None") provider = tracker.active_provider();
        }

        if (cfg.relight_enabled) {
            tracker.apply_relight(proc_rgb, w, h, face_ptr,
                                  alpha.empty() ? nullptr : alpha.data(), cfg.relight_intensity);
        }
        if (cfg.enhance_enabled || cfg.eye_assist_enabled) {
            tracker.apply_enhancements(proc_rgb, w, h, face_ptr, cfg);
        }
        if (cfg.auto_frame_enabled) {
            tracker.apply_auto_frame(proc_rgb, w, h, face_ptr, cfg.auto_frame_zoom, cfg.auto_frame_speed);
        }

        // Write processed frame to v4l2loopback if available (auto-select first detected loopback if configured path missing)
        std::string target_vcam = cfg.virtual_cam_device;
        std::error_code v_ec;
        if (target_vcam.empty() || !std::filesystem::exists(target_vcam, v_ec)) {
            auto loops = list_loopback_outputs();
            if (!loops.empty()) target_vcam = loops[0].path;
        }
        bool vcam_ok = false;
        if (!target_vcam.empty() && std::filesystem::exists(target_vcam, v_ec)) {
            if (!vcam.is_open() || active_vcam != target_vcam) {
                std::string err;
                if (vcam.open(target_vcam, w, h, &err)) {
                    active_vcam = target_vcam;
                }
            }
            if (vcam.is_open()) {
                vcam_ok = vcam.write_rgb(proc_rgb.data(), w, h);
            }
        } else if (vcam.is_open()) {
            vcam.close();
            active_vcam.clear();
        }

        // Preview-only before/after split line
        if (cfg.preview_split_compare > 0.005f) {
            img::apply_split_compare(orig_rgb.data(), proc_rgb.data(), w, h, cfg.preview_split_compare);
        }

        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            preview_rgb_ = std::move(proc_rgb);
            preview_w_ = w;
            preview_h_ = h;
            ++frame_seq_;
        }

        auto t1 = clock::now();
        float lat_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
        ++fps_frames;
        float fps_elapsed = std::chrono::duration<float>(t1 - last_fps_ts).count();
        if (fps_elapsed >= 0.5f) {
            cur_fps = static_cast<float>(fps_frames) / fps_elapsed;
            fps_frames = 0;
            last_fps_ts = t1;
        }

        {
            std::lock_guard<std::mutex> lk(status_mutex_);
            telemetry_.using_test_cam = using_test;
            telemetry_.vcam_active = vcam_ok;
            telemetry_.active_provider = provider;
            telemetry_.active_model = matting.is_initialized() ? matting.model_id() : "";
            telemetry_.status = status_msg;
            telemetry_.eye_status = tracker.eye_status();
            telemetry_.fps = cur_fps;
            telemetry_.latency_ms = lat_ms;
            telemetry_.width = w;
            telemetry_.height = h;
            telemetry_.frame_seq = frame_seq_;
        }

        ++frame_num;
        float target_ms = 1000.0f / static_cast<float>(std::max(10, cfg.fps));
        if (lat_ms < target_ms) {
            std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(target_ms - lat_ms)));
        }
    }

    cap.close();
    vcam.close();
}

} // namespace opencast
