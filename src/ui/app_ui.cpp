#include "ui/app_ui.hpp"
#include "ui/x11_gl_window.hpp"

#include "audio/audio_devices.hpp"
#include "audio/audio_pipeline.hpp"
#include "core/gpu_probe.hpp"
#include "core/logger.hpp"
#include "core/maxine_plugin.hpp"
#include "core/model_registry.hpp"
#include "video/v4l2_device.hpp"
#include "video/video_pipeline.hpp"

#include <imgui.h>
#include <backends/imgui_impl_opengl3.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace opencast {

namespace {
constexpr unsigned int kGL_COLOR_BUFFER_BIT = 0x00004000;
constexpr unsigned int kGL_TEXTURE_2D       = 0x0DE1;
constexpr unsigned int kGL_TEXTURE_MIN_FILTER = 0x2801;
constexpr unsigned int kGL_TEXTURE_MAG_FILTER = 0x2800;
constexpr unsigned int kGL_TEXTURE_WRAP_S   = 0x2802;
constexpr unsigned int kGL_TEXTURE_WRAP_T   = 0x2803;
constexpr int kGL_LINEAR                    = 0x2601;
constexpr int kGL_CLAMP_TO_EDGE             = 0x812F;
constexpr unsigned int kGL_RGB              = 0x1907;
constexpr unsigned int kGL_UNSIGNED_BYTE    = 0x1401;
constexpr unsigned int kGL_UNPACK_ALIGNMENT = 0x0CF5;

void apply_studio_theme() {
    ImGui::StyleColorsDark();
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowRounding = 8.0f;
    s.ChildRounding = 8.0f;
    s.FrameRounding = 6.0f;
    s.GrabRounding = 6.0f;
    s.TabRounding = 6.0f;
    s.WindowPadding = ImVec2(14.0f, 14.0f);
    s.FramePadding = ImVec2(10.0f, 6.0f);
    s.ItemSpacing = ImVec2(10.0f, 8.0f);

    ImVec4* c = s.Colors;
    c[ImGuiCol_WindowBg]         = ImVec4(0.07f, 0.08f, 0.10f, 1.00f);
    c[ImGuiCol_ChildBg]          = ImVec4(0.10f, 0.12f, 0.14f, 1.00f);
    c[ImGuiCol_FrameBg]          = ImVec4(0.14f, 0.16f, 0.20f, 1.00f);
    c[ImGuiCol_FrameBgHovered]   = ImVec4(0.18f, 0.22f, 0.26f, 1.00f);
    c[ImGuiCol_FrameBgActive]    = ImVec4(0.20f, 0.27f, 0.25f, 1.00f);
    c[ImGuiCol_Button]           = ImVec4(0.16f, 0.20f, 0.24f, 1.00f);
    c[ImGuiCol_ButtonHovered]    = ImVec4(0.20f, 0.36f, 0.28f, 1.00f);
    c[ImGuiCol_ButtonActive]     = ImVec4(0.22f, 0.56f, 0.38f, 1.00f);
    c[ImGuiCol_CheckMark]        = ImVec4(0.46f, 0.86f, 0.51f, 1.00f);
    c[ImGuiCol_SliderGrab]       = ImVec4(0.46f, 0.86f, 0.51f, 1.00f);
    c[ImGuiCol_SliderGrabActive] = ImVec4(0.58f, 0.94f, 0.62f, 1.00f);
    c[ImGuiCol_Tab]              = ImVec4(0.11f, 0.13f, 0.16f, 1.00f);
    c[ImGuiCol_TabHovered]       = ImVec4(0.20f, 0.42f, 0.30f, 1.00f);
    c[ImGuiCol_TabSelected]      = ImVec4(0.18f, 0.38f, 0.27f, 1.00f);
    c[ImGuiCol_Header]           = ImVec4(0.18f, 0.36f, 0.26f, 0.80f);
    c[ImGuiCol_HeaderHovered]    = ImVec4(0.22f, 0.46f, 0.32f, 0.90f);
    c[ImGuiCol_PlotHistogram]    = ImVec4(0.46f, 0.86f, 0.51f, 1.00f);
    c[ImGuiCol_Border]           = ImVec4(0.20f, 0.24f, 0.28f, 0.70f);
}

float db_to_meter(float db) {
    return std::clamp((db + 60.0f) / 60.0f, 0.0f, 1.0f);
}

struct DownloadTaskState {
    std::mutex mu;
    std::atomic<bool> busy{false};
    std::atomic<bool> failed{false};
    std::atomic<bool> has_message{false};
    std::atomic<bool> probe_refresh_needed{false};
    std::atomic<bool> models_changed{false};
    std::string label;
    std::string status;
    float progress = 0.0f;
};
} // namespace

int run_gui_app(AppConfig& cfg) {
    X11GlWindow win;
    std::string err;
    if (!win.create(std::string("OpenCast Studio v") + OPENCAST_VERSION + " (" + OPENCAST_VARIANT + ")", 1280, 760, &err)) {
        OC_LOG_ERROR("ui", err);
        return 1;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    apply_studio_theme();

    if (!ImGui_ImplOpenGL3_Init("#version 130")) {
        OC_LOG_ERROR("ui", "Failed to initialize ImGui OpenGL3 backend");
        ImGui::DestroyContext();
        return 1;
    }

    // Start video pipeline (automatically falls back to Test Camera when no webcam exists)
    VideoPipeline video;
    video.update_config(cfg);
    video.start();

    AudioPipeline audio;
    audio.update_config(cfg);

    SystemProbe sys = probe_system();
    auto audio_srcs = list_audio_sources(false, false);
    auto audio_snks = list_audio_sinks(false);
    auto phys_cams = list_physical_cameras();
    auto loop_cams = list_loopback_outputs();

    // OpenGL preview texture
    unsigned int preview_tex = 0;
    int tex_w = 0, tex_h = 0;
    uint64_t last_seq = 0;
    std::vector<uint8_t> frame_buf;
    if (win.gl().gen_textures) win.gl().gen_textures(1, &preview_tex);

    DownloadTaskState dl_state;
    std::thread dl_thread;
    auto start_starter_pack = [&]() {
        if (dl_state.busy.load()) return;
        if (dl_thread.joinable()) dl_thread.join();
        dl_state.busy.store(true);
        dl_state.failed.store(false);
        dl_state.has_message.store(true);
        dl_thread = std::thread([&]() {
            const char* starter[] = {"deepfilternet3", "yunet", "isnet"};
            bool any_err = false;
            std::string last_err;
            for (const char* id : starter) {
                if (is_model_installed(id)) continue;
                std::string derr;
                if (!download_model(id, nullptr, &derr, [&](uint64_t done, uint64_t tot, const std::string& st) {
                        std::lock_guard<std::mutex> lk(dl_state.mu);
                        dl_state.label = std::string("Starter Pack (") + id + ")";
                        dl_state.status = st;
                        dl_state.progress = (tot > 0) ? static_cast<float>(done) / tot : 0.0f;
                    })) {
                    any_err = true;
                    last_err = std::string(id) + ": " + derr;
                    break;
                }
            }
            {
                std::lock_guard<std::mutex> lk(dl_state.mu);
                dl_state.label = "Starter Pack";
                if (any_err) {
                    dl_state.failed.store(true);
                    dl_state.status = "Error: " + last_err;
                } else {
                    dl_state.failed.store(false);
                    dl_state.status = "Installed DeepFilterNet3, YuNet, and IS-Net — active live!";
                }
            }
            dl_state.models_changed.store(true);
            dl_state.probe_refresh_needed.store(true);
            dl_state.busy.store(false);
        });
    };

    char bg_path_buf[512] = {};
    char maxine_buf[512] = {};
    std::snprintf(bg_path_buf, sizeof(bg_path_buf), "%s", cfg.bg_image_path.c_str());
    std::snprintf(maxine_buf, sizeof(maxine_buf), "%s", cfg.maxine_sdk_dir.c_str());
    MaxineStatus maxine = probe_maxine_sdk(cfg.maxine_sdk_dir);

    bool dirty = false;
    while (win.poll_events()) {
        // Safely apply background-thread notifications on the main UI thread.
        if (dl_state.models_changed.exchange(false)) {
            video.notify_models_changed();
            audio.notify_models_changed();
        }
        if (dl_state.probe_refresh_needed.exchange(false)) {
            sys = probe_system();
            audio_srcs = list_audio_sources(false, false);
            audio_snks = list_audio_sinks(false);
            phys_cams = list_physical_cameras();
            loop_cams = list_loopback_outputs();
        }

        // Upload latest video frame if updated
        int fw = 0, fh = 0;
        if (preview_tex && video.copy_latest_frame(frame_buf, fw, fh, last_seq) && fw > 0 && fh > 0) {
            const auto& gl = win.gl();
            gl.bind_texture(kGL_TEXTURE_2D, preview_tex);
            gl.pixel_storei(kGL_UNPACK_ALIGNMENT, 1);
            if (fw != tex_w || fh != tex_h) {
                gl.tex_parameteri(kGL_TEXTURE_2D, kGL_TEXTURE_MIN_FILTER, kGL_LINEAR);
                gl.tex_parameteri(kGL_TEXTURE_2D, kGL_TEXTURE_MAG_FILTER, kGL_LINEAR);
                gl.tex_parameteri(kGL_TEXTURE_2D, kGL_TEXTURE_WRAP_S, kGL_CLAMP_TO_EDGE);
                gl.tex_parameteri(kGL_TEXTURE_2D, kGL_TEXTURE_WRAP_T, kGL_CLAMP_TO_EDGE);
                gl.tex_image_2d(kGL_TEXTURE_2D, 0, kGL_RGB, fw, fh, 0, kGL_RGB, kGL_UNSIGNED_BYTE, frame_buf.data());
                tex_w = fw;
                tex_h = fh;
            } else {
                gl.tex_sub_image_2d(kGL_TEXTURE_2D, 0, 0, 0, fw, fh, kGL_RGB, kGL_UNSIGNED_BYTE, frame_buf.data());
            }
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui::NewFrame();

        int win_w = 1280, win_h = 760;
        win.get_size(win_w, win_h);
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(static_cast<float>(win_w), static_cast<float>(win_h)));
        ImGui::Begin("##OpenCastRoot", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoBringToFrontOnFocus);

        auto vtel = video.telemetry();
        auto atel = audio.telemetry();

        // Top Header Bar
        ImGui::TextColored(ImVec4(0.46f, 0.86f, 0.51f, 1.0f), "OPENCAST STUDIO");
        ImGui::SameLine();
        ImGui::TextDisabled("v%s (%s / %s)", OPENCAST_VERSION, OPENCAST_VARIANT, sys.package_env.c_str());
        ImGui::SameLine(ImGui::GetWindowWidth() - 280.0f);
        if (ImGui::Button("Save Config")) save_config(cfg);
        ImGui::SameLine();
        if (ImGui::Button("Refresh Devices")) {
            sys = probe_system();
            audio_srcs = list_audio_sources(false, false);
            audio_snks = list_audio_sinks(false);
            phys_cams = list_physical_cameras();
            loop_cams = list_loopback_outputs();
        }
        ImGui::Separator();

        // Compact first-run Starter Pack notice bar
        bool starter_ready = is_model_installed("deepfilternet3") &&
                             is_model_installed("yunet") &&
                             is_model_installed("isnet");
        if (!starter_ready && !dl_state.busy.load()) {
            ImGui::TextColored(ImVec4(0.95f, 0.78f, 0.30f, 1.0f),
                               "First run: starter AI models missing (DeepFilterNet3 + YuNet + IS-Net).");
            ImGui::SameLine();
            if (ImGui::SmallButton("Download Starter Pack")) {
                start_starter_pack();
            }
            ImGui::Separator();
        }
        if (dl_state.has_message.load()) {
            std::lock_guard<std::mutex> lk(dl_state.mu);
            ImVec4 col = dl_state.failed.load()
                ? ImVec4(0.95f, 0.55f, 0.30f, 1.0f)
                : ImVec4(0.46f, 0.86f, 0.51f, 1.0f);
            ImGui::TextColored(col, "%s: %s", dl_state.label.c_str(), dl_state.status.c_str());
            if (!dl_state.busy.load()) {
                ImGui::SameLine();
                if (ImGui::SmallButton("Dismiss")) {
                    dl_state.has_message.store(false);
                }
            }
            ImGui::Separator();
        }

        float left_w = std::max(420.0f, ImGui::GetContentRegionAvail().x * 0.56f);
        // ── Left Pane: Live Camera Preview ──
        ImGui::BeginChild("##PreviewPane", ImVec2(left_w, 0.0f), true);
        ImGui::Text("Camera Preview  |  %.1f FPS  |  %.1f ms  |  EP: %s",
                    vtel.fps, vtel.latency_ms, vtel.active_provider.c_str());
        ImGui::SameLine();
        ImGui::TextColored(vtel.vcam_active ? ImVec4(0.46f, 0.86f, 0.51f, 1.0f) : ImVec4(0.85f, 0.65f, 0.25f, 1.0f),
                           vtel.vcam_active ? "[VCAM LIVE]" : "[VCAM OFF]");

        float avail_w = ImGui::GetContentRegionAvail().x;
        float avail_h = ImGui::GetContentRegionAvail().y - 84.0f;
        if (tex_w > 0 && tex_h > 0 && avail_w > 10.0f && avail_h > 10.0f) {
            float aspect = static_cast<float>(tex_w) / static_cast<float>(tex_h);
            float disp_w = avail_w;
            float disp_h = disp_w / aspect;
            if (disp_h > avail_h) {
                disp_h = avail_h;
                disp_w = disp_h * aspect;
            }
            float pad_x = (avail_w - disp_w) * 0.5f;
            if (pad_x > 0.0f) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad_x);
            ImGui::Image(ImTextureRef(static_cast<ImTextureID>(preview_tex)), ImVec2(disp_w, disp_h));
        } else {
            ImGui::Dummy(ImVec2(avail_w, std::max(100.0f, avail_h)));
        }

        ImGui::Separator();
        if (ImGui::Checkbox("Test Camera", &cfg.use_test_camera)) dirty = true;
        ImGui::SameLine();
        if (ImGui::Checkbox("Mirror", &cfg.mirror)) dirty = true;
        ImGui::SameLine();
        bool paused = video.is_paused();
        if (ImGui::Checkbox("Pause", &paused)) video.set_paused(paused);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(160.0f);
        if (ImGui::SliderFloat("Before/After", &cfg.preview_split_compare, 0.0f, 1.0f, "%.2f")) dirty = true;
        ImGui::TextDisabled("%s", vtel.status.c_str());
        ImGui::EndChild();

        ImGui::SameLine();

        // ── Right Pane: Tabbed Studio Controls ──
        ImGui::BeginChild("##ControlPane", ImVec2(0.0f, 0.0f), true);
        if (ImGui::BeginTabBar("##StudioTabs")) {

            // MICROPHONE TAB
            if (ImGui::BeginTabItem("Microphone")) {
                ImGui::TextWrapped("Virtual Mic Status: %s", atel.mic_status.c_str());
                if (!atel.mic_running) {
                    if (ImGui::Button("Start Virtual Microphone", ImVec2(-1, 34))) {
                        audio.update_config(cfg);
                        audio.start_mic();
                    }
                } else {
                    if (ImGui::Button("Stop Virtual Microphone", ImVec2(-1, 34))) {
                        audio.stop_mic();
                    }
                }
                ImGui::Separator();

                std::string cur_mic = cfg.mic_device.empty() ? "System Default" : cfg.mic_device;
                if (ImGui::BeginCombo("Input Mic", cur_mic.c_str())) {
                    if (ImGui::Selectable("System Default", cfg.mic_device.empty())) {
                        cfg.mic_device.clear();
                        dirty = true;
                    }
                    for (const auto& s : audio_srcs) {
                        bool sel = (cfg.mic_device == s.name);
                        if (ImGui::Selectable((s.description + "##" + s.name).c_str(), sel)) {
                            cfg.mic_device = s.name;
                            dirty = true;
                        }
                    }
                    ImGui::EndCombo();
                }

                if (ImGui::Checkbox("DeepFilterNet3 Noise Removal", &cfg.mic_denoise_enabled)) dirty = true;
                if (ImGui::SliderFloat("Strength", &cfg.mic_denoise_strength, 0.0f, 1.0f, "%.2f")) dirty = true;
                if (ImGui::SliderFloat("Attenuation Limit (dB)", &cfg.mic_atten_lim_db, 0.0f, 100.0f, "%.0f dB")) dirty = true;
                ImGui::TextDisabled("Live LSNR: %.1f dB  |  Output Node: opencast_mic", atel.mic_lsnr_db);

                ImGui::Separator();
                ImGui::Text("Input / Output Meters");
                ImGui::ProgressBar(db_to_meter(atel.mic_in_rms_db), ImVec2(-1, 12), "IN");
                ImGui::ProgressBar(db_to_meter(atel.mic_out_rms_db), ImVec2(-1, 12), "OUT");

                ImGui::Separator();
                ImGui::Text("Voice FX Chain");
                if (ImGui::Checkbox("High-Pass Filter", &cfg.voice_fx.hpf_enabled)) dirty = true;
                ImGui::SameLine();
                ImGui::SetNextItemWidth(140.0f);
                if (ImGui::SliderFloat("HPF Hz", &cfg.voice_fx.hpf_hz, 20.0f, 300.0f, "%.0f Hz")) dirty = true;
                if (ImGui::Checkbox("Noise Gate", &cfg.voice_fx.gate_enabled)) dirty = true;
                ImGui::SameLine();
                ImGui::SetNextItemWidth(140.0f);
                if (ImGui::SliderFloat("Gate dB", &cfg.voice_fx.gate_threshold_db, -70.0f, -15.0f, "%.0f dB")) dirty = true;
                if (ImGui::SliderFloat("Warmth", &cfg.voice_fx.warmth, 0.0f, 1.0f, "%.2f")) dirty = true;
                if (ImGui::Checkbox("Compressor", &cfg.voice_fx.compressor_enabled)) dirty = true;
                ImGui::SameLine();
                if (ImGui::Checkbox("Limiter", &cfg.voice_fx.limiter_enabled)) dirty = true;
                if (ImGui::SliderFloat("Output Gain (dB)", &cfg.voice_fx.gain_db, -18.0f, 18.0f, "%+.1f dB")) dirty = true;
                ImGui::EndTabItem();
            }

            // SPEAKERS TAB
            if (ImGui::BeginTabItem("Speakers")) {
                ImGui::TextWrapped("Virtual Speakers Status: %s", atel.spk_status.c_str());
                if (!atel.spk_running) {
                    if (ImGui::Button("Start Virtual Speakers", ImVec2(-1, 34))) {
                        audio.update_config(cfg);
                        audio.start_speakers();
                    }
                } else {
                    if (ImGui::Button("Stop Virtual Speakers", ImVec2(-1, 34))) {
                        audio.stop_speakers();
                    }
                }
                ImGui::Separator();
                std::string cur_spk = cfg.speaker_device.empty() ? "System Default" : cfg.speaker_device;
                if (ImGui::BeginCombo("Real Output Device", cur_spk.c_str())) {
                    if (ImGui::Selectable("System Default", cfg.speaker_device.empty())) {
                        cfg.speaker_device.clear();
                        dirty = true;
                    }
                    for (const auto& s : audio_snks) {
                        bool sel = (cfg.speaker_device == s.name);
                        if (ImGui::Selectable((s.description + "##" + s.name).c_str(), sel)) {
                            cfg.speaker_device = s.name;
                            dirty = true;
                        }
                    }
                    ImGui::EndCombo();
                }
                if (ImGui::Checkbox("Denoise Incoming Speech", &cfg.speaker_denoise_enabled)) dirty = true;
                if (ImGui::SliderFloat("Speaker Strength", &cfg.speaker_denoise_strength, 0.0f, 1.0f, "%.2f")) dirty = true;
                ImGui::ProgressBar(db_to_meter(atel.spk_in_rms_db), ImVec2(-1, 12), "IN");
                ImGui::ProgressBar(db_to_meter(atel.spk_out_rms_db), ImVec2(-1, 12), "OUT");
                ImGui::EndTabItem();
            }

            // CAMERA TAB
            if (ImGui::BeginTabItem("Camera")) {
                std::string cam_lbl = cfg.camera_device.empty() ? "Auto-Detect" : cfg.camera_device;
                if (ImGui::BeginCombo("Webcam", cam_lbl.c_str())) {
                    if (ImGui::Selectable("Auto-Detect", cfg.camera_device.empty())) {
                        cfg.camera_device.clear();
                        dirty = true;
                    }
                    for (const auto& c : phys_cams) {
                        if (ImGui::Selectable((c.path + " (" + c.card + ")").c_str(), cfg.camera_device == c.path)) {
                            cfg.camera_device = c.path;
                            dirty = true;
                        }
                    }
                    ImGui::EndCombo();
                }
                const char* res_labels[] = {"640 x 360 (Light)", "1280 x 720 (HD)", "1920 x 1080 (Full HD)"};
                const int res_w[] = {640, 1280, 1920};
                const int res_h[] = {360, 720, 1080};
                int res_idx = 1;
                for (int i = 0; i < 3; ++i) if (cfg.width == res_w[i] && cfg.height == res_h[i]) res_idx = i;
                ImGui::SetNextItemWidth(160.0f);
                if (ImGui::Combo("Resolution", &res_idx, res_labels, 3)) {
                    cfg.width = res_w[res_idx];
                    cfg.height = res_h[res_idx];
                    dirty = true;
                }
                ImGui::SameLine();
                const char* fps_labels[] = {"15 FPS", "24 FPS", "30 FPS", "60 FPS"};
                const int fps_vals[] = {15, 24, 30, 60};
                int fps_idx = 2;
                for (int i = 0; i < 4; ++i) if (cfg.fps == fps_vals[i]) fps_idx = i;
                ImGui::SetNextItemWidth(100.0f);
                if (ImGui::Combo("FPS", &fps_idx, fps_labels, 4)) {
                    cfg.fps = fps_vals[fps_idx];
                    dirty = true;
                }

                std::string vcam_lbl = cfg.virtual_cam_device.empty() ? "/dev/video10" : cfg.virtual_cam_device;
                if (ImGui::BeginCombo("Virtual Cam Out", vcam_lbl.c_str())) {
                    if (ImGui::Selectable("/dev/video10 (default)", cfg.virtual_cam_device == "/dev/video10")) {
                        cfg.virtual_cam_device = "/dev/video10";
                        dirty = true;
                    }
                    for (const auto& l : loop_cams) {
                        if (ImGui::Selectable((l.path + " (" + l.card + ")").c_str(), cfg.virtual_cam_device == l.path)) {
                            cfg.virtual_cam_device = l.path;
                            dirty = true;
                        }
                    }
                    ImGui::EndCombo();
                }

                ImGui::TextDisabled("v4l2loopback: %s (%zu outputs)",
                                    sys.v4l2loopback_loaded ? "loaded" : "not loaded",
                                    loop_cams.size());
                if (!sys.v4l2loopback_loaded) {
                    ImGui::SameLine();
                    if (ImGui::SmallButton("Copy Setup Command")) {
                        ImGui::SetClipboardText("bash /usr/share/opencast/scripts/setup_v4l2loopback.sh");
                    }
                }
                ImGui::Separator();

                const char* bg_items[] = {"Off", "Blur", "Replace (Image)", "Remove (Solid / Green Screen)"};
                int bg_idx = static_cast<int>(cfg.bg_mode);
                if (ImGui::Combo("Background Effect", &bg_idx, bg_items, 4)) {
                    cfg.bg_mode = static_cast<BgMode>(bg_idx);
                    dirty = true;
                }
                const char* mat_ids[] = {"isnet", "birefnet", "rvm_mobile", "rvm_resnet"};
                const char* mat_labels[] = {
                    "IS-Net (Apache-2.0)",
                    "BiRefNet (MIT, High Quality)",
                    "RVM MobileNetV3 (GPL-3.0 opt.)",
                    "RVM ResNet50 (GPL-3.0 opt.)",
                };
                int mat_idx = 0;
                for (int i = 0; i < 4; ++i) if (cfg.matting_model == mat_ids[i]) mat_idx = i;
                if (ImGui::Combo("Matting Model", &mat_idx, mat_labels, 4)) {
                    cfg.matting_model = mat_ids[mat_idx];
                    dirty = true;
                }
                const char* presets[] = {"Ultra", "Quality", "Balanced", "Performance", "CPU Balanced", "CPU Light"};
                int pr_idx = static_cast<int>(cfg.perf_preset);
                if (ImGui::Combo("Performance Preset", &pr_idx, presets, 6)) {
                    cfg.perf_preset = static_cast<PerfPreset>(pr_idx);
                    dirty = true;
                }
                if (cfg.bg_mode == BgMode::Blur) {
                    if (ImGui::SliderFloat("Blur Strength", &cfg.blur_strength, 0.0f, 1.0f, "%.2f")) dirty = true;
                } else if (cfg.bg_mode == BgMode::Replace) {
                    if (ImGui::InputText("Image Path", bg_path_buf, sizeof(bg_path_buf))) {
                        cfg.bg_image_path = bg_path_buf;
                        dirty = true;
                    }
                } else if (cfg.bg_mode == BgMode::Remove) {
                    float col[3] = {cfg.bg_color_rgb[0] / 255.0f, cfg.bg_color_rgb[1] / 255.0f, cfg.bg_color_rgb[2] / 255.0f};
                    if (ImGui::ColorEdit3("Chroma Color", col)) {
                        cfg.bg_color_rgb = {static_cast<unsigned char>(col[0] * 255),
                                            static_cast<unsigned char>(col[1] * 255),
                                            static_cast<unsigned char>(col[2] * 255)};
                        dirty = true;
                    }
                }
                if (ImGui::SliderFloat("Edge Softness", &cfg.edge_softness, 0.0f, 1.0f, "%.2f")) dirty = true;
                if (ImGui::SliderInt("Edge Dilate/Erode", &cfg.edge_dilate, -6, 6)) dirty = true;
                if (ImGui::SliderFloat("Temporal Smooth", &cfg.temporal_smooth, 0.0f, 0.95f, "%.2f")) dirty = true;

                ImGui::Separator();
                if (ImGui::Checkbox("Auto-Frame (YuNet)", &cfg.auto_frame_enabled)) dirty = true;
                if (cfg.auto_frame_enabled) {
                    if (ImGui::SliderFloat("Zoom", &cfg.auto_frame_zoom, 1.12f, 2.2f, "%.2fx")) dirty = true;
                    if (ImGui::SliderFloat("Tracking Speed", &cfg.auto_frame_speed, 0.02f, 0.5f, "%.2f")) dirty = true;
                }
                if (ImGui::Checkbox("Face Relighting", &cfg.relight_enabled)) dirty = true;
                if (cfg.relight_enabled) {
                    if (ImGui::SliderFloat("Fill Intensity", &cfg.relight_intensity, 0.0f, 1.0f, "%.2f")) dirty = true;
                }
                if (ImGui::Checkbox("Video Enhancement", &cfg.enhance_enabled)) dirty = true;
                if (cfg.enhance_enabled) {
                    if (ImGui::SliderFloat("Low-Light Denoise", &cfg.lowlight_denoise, 0.0f, 1.0f, "%.2f")) dirty = true;
                    if (ImGui::SliderFloat("Skin Smooth", &cfg.skin_smooth, 0.0f, 1.0f, "%.2f")) dirty = true;
                    if (ImGui::SliderFloat("Face Enhance", &cfg.face_enhance, 0.0f, 1.0f, "%.2f")) dirty = true;
                    if (ImGui::SliderFloat("Sharpen", &cfg.sharpen, 0.0f, 1.0f, "%.2f")) dirty = true;
                    if (ImGui::SliderFloat("Vignette", &cfg.vignette, 0.0f, 1.0f, "%.2f")) dirty = true;
                }
                if (ImGui::Checkbox("Eye Clarity Assist", &cfg.eye_assist_enabled)) dirty = true;
                if (cfg.eye_assist_enabled) {
                    ImGui::SameLine();
                    ImGui::TextDisabled("(%s)", vtel.eye_status.c_str());
                    if (ImGui::SliderFloat("Eye Intensity", &cfg.eye_assist_intensity, 0.0f, 1.0f, "%.2f")) dirty = true;
                }
                ImGui::EndTabItem();
            }

            // MODELS & GPU TAB
            if (ImGui::BeginTabItem("Models & GPU")) {
                ImGui::Text("Driver: %s", sys.libcuda_present ? "libcuda.so.1 found" : "No NVIDIA driver (CPU mode)");
                if (!sys.gpus.empty()) {
                    for (const auto& g : sys.gpus) {
                        ImGui::TextDisabled("  GPU[%d]: %s (%llu MiB)",
                                            g.index, g.name.c_str(),
                                            static_cast<unsigned long long>(g.total_mem_bytes / (1024ULL * 1024ULL)));
                    }
                }
                const char* provs[] = {"Auto (CUDA -> CPU)", "CUDA", "TensorRT (-> CUDA -> CPU)", "CPU Only"};
                int p_idx = static_cast<int>(cfg.provider_pref);
                if (ImGui::Combo("Compute Provider", &p_idx, provs, 4)) {
                    cfg.provider_pref = static_cast<ProviderPref>(p_idx);
                    dirty = true;
                }
                if (!sys.ort_cuda_provider_lib_found && !dl_state.busy.load()) {
                    if (ImGui::Button("Download CUDA Runtime (ONNX Runtime GPU 1.24.4 + CUDA 12)")) {
                        int cuda_maj = 12;
                        if (dl_thread.joinable()) dl_thread.join();
                        dl_state.busy.store(true);
                        dl_state.failed.store(false);
                        dl_state.has_message.store(true);
                        dl_thread = std::thread([&, cuda_maj]() {
                            std::string derr;
                            bool ok = install_cuda_runtime(cuda_maj, &derr, [&](uint64_t done, uint64_t tot, const std::string& st) {
                                std::lock_guard<std::mutex> lk(dl_state.mu);
                                dl_state.label = "CUDA Runtime";
                                dl_state.status = st;
                                dl_state.progress = (tot > 0) ? static_cast<float>(done) / tot : 0.0f;
                            });
                            {
                                std::lock_guard<std::mutex> lk(dl_state.mu);
                                dl_state.label = "CUDA Runtime";
                                if (!ok) {
                                    dl_state.failed.store(true);
                                    dl_state.status = "Error: " + derr;
                                } else {
                                    dl_state.failed.store(false);
                                    dl_state.status = "Installed — restart OpenCast to activate the CUDA execution provider.";
                                }
                            }
                            dl_state.probe_refresh_needed.store(true);
                            dl_state.busy.store(false);
                        });
                    }
                } else if (sys.ort_cuda_provider_lib_found && sys.cuda_runtime_downloaded) {
                    ImGui::TextDisabled("Downloaded CUDA runtime ready — restart OpenCast to activate if currently on CPU.");
                }
                if (dl_state.has_message.load()) {
                    std::lock_guard<std::mutex> lk(dl_state.mu);
                    ImVec4 col = dl_state.failed.load()
                        ? ImVec4(0.95f, 0.55f, 0.30f, 1.0f)
                        : ImVec4(0.46f, 0.86f, 0.51f, 1.0f);
                    ImGui::TextColored(col, "%s: %s", dl_state.label.c_str(), dl_state.status.c_str());
                }

                ImGui::Separator();
                ImGui::Text("SHA-256 Verified Model Catalog");
                if (!starter_ready && !dl_state.busy.load()) {
                    if (ImGui::Button("Download Starter Pack (DeepFilterNet3 + YuNet + IS-Net)")) {
                        start_starter_pack();
                    }
                }
                for (const auto& m : model_catalog()) {
                    bool inst = is_model_installed(m.id);
                    ImGui::PushID(m.id.c_str());
                    ImGui::Text("%s [%s] (%.1f MB) — %s",
                                m.display_name.c_str(), m.license.c_str(),
                                static_cast<double>(m.approx_bytes) / (1024.0 * 1024.0),
                                inst ? "Installed" : "Not Downloaded");
                    if (!inst && !dl_state.busy.load()) {
                        if (ImGui::SmallButton("Download")) {
                            std::string mid = m.id;
                            if (dl_thread.joinable()) dl_thread.join();
                            dl_state.busy.store(true);
                            dl_state.failed.store(false);
                            dl_state.has_message.store(true);
                            dl_thread = std::thread([&, mid]() {
                                std::string derr;
                                bool ok = download_model(mid, nullptr, &derr, [&](uint64_t done, uint64_t tot, const std::string& st) {
                                    std::lock_guard<std::mutex> lk(dl_state.mu);
                                    dl_state.label = mid;
                                    dl_state.status = st;
                                    dl_state.progress = (tot > 0) ? static_cast<float>(done) / tot : 0.0f;
                                });
                                {
                                    std::lock_guard<std::mutex> lk(dl_state.mu);
                                    dl_state.label = mid;
                                    if (!ok) {
                                        dl_state.failed.store(true);
                                        dl_state.status = "Error: " + derr;
                                    } else {
                                        dl_state.failed.store(false);
                                        dl_state.status = "Verified and installed — loading live!";
                                    }
                                }
                                dl_state.models_changed.store(true);
                                dl_state.busy.store(false);
                            });
                        }
                    } else if (inst) {
                        if (ImGui::SmallButton("Delete")) remove_model(m.id);
                    }
                    ImGui::PopID();
                }

                ImGui::Separator();
                ImGui::Text("Optional BYO NVIDIA Maxine Linux SDK");
                if (ImGui::InputText("Maxine Dir", maxine_buf, sizeof(maxine_buf))) {
                    cfg.maxine_sdk_dir = maxine_buf;
                    dirty = true;
                }
                if (ImGui::Button("Probe Maxine SDK")) maxine = probe_maxine_sdk(cfg.maxine_sdk_dir);
                ImGui::TextWrapped("%s", maxine.detail.c_str());
                ImGui::EndTabItem();
            }

            // DIAGNOSTICS TAB
            if (ImGui::BeginTabItem("Diagnostics")) {
                std::string report = format_system_probe_text(sys);
                if (ImGui::Button("Copy Diagnostics")) {
                    ImGui::SetClipboardText((report + "\n--- Recent Logs ---\n" + Logger::instance().format_recent(80)).c_str());
                }
                ImGui::TextUnformatted(report.c_str());
                ImGui::Separator();
                ImGui::Text("Recent Logs");
                ImGui::BeginChild("##Logs", ImVec2(0, 0), true);
                std::string logs = Logger::instance().format_recent(120);
                ImGui::TextUnformatted(logs.c_str());
                ImGui::EndChild();
                ImGui::EndTabItem();
            }

            ImGui::EndTabBar();
        }
        ImGui::EndChild();

        ImGui::End();

        if (dirty) {
            video.update_config(cfg);
            audio.update_config(cfg);
            dirty = false;
        }

        ImGui::Render();
        if (win.gl().viewport) win.gl().viewport(0, 0, win_w, win_h);
        if (win.gl().clear_color) win.gl().clear_color(0.06f, 0.07f, 0.09f, 1.0f);
        if (win.gl().clear) win.gl().clear(kGL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        win.swap_buffers();
    }

    if (dl_thread.joinable()) dl_thread.join();
    audio.stop_all();
    video.stop();
    if (preview_tex && win.gl().delete_textures) win.gl().delete_textures(1, &preview_tex);
    save_config(cfg);
    ImGui_ImplOpenGL3_Shutdown();
    ImGui::DestroyContext();
    win.destroy();
    return 0;
}

} // namespace opencast
