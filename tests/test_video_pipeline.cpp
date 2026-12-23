#include "core/model_registry.hpp"
#include "video/face_tracker.hpp"
#include "video/image_ops.hpp"
#include "video/video_pipeline.hpp"

#include <cmath>
#include <iostream>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
        return 1; \
    } \
} while (0)

int main() {
    using namespace opencast;
    std::cout << "[test_video_pipeline] Starting video tests...\n";

    const int w = 320, h = 240;
    std::vector<uint8_t> rgb;
    img::generate_test_frame(rgb, w, h, 0.3);
    CHECK(rgb.size() == static_cast<size_t>(w) * h * 3);

    // 1. YUYV <-> RGB roundtrip
    std::vector<uint8_t> yuyv, rt;
    img::rgb_to_yuyv(rgb.data(), w, h, yuyv);
    CHECK(yuyv.size() == static_cast<size_t>(w) * h * 2);
    img::yuyv_to_rgb(yuyv.data(), w, h, rt);
    double sum_diff = 0.0;
    for (size_t i = 0; i < rgb.size(); ++i) sum_diff += std::abs(int(rgb[i]) - int(rt[i]));
    double mae = sum_diff / static_cast<double>(rgb.size());
    std::cout << "[test_video_pipeline] YUYV roundtrip MAE=" << mae << "\n";
    CHECK(mae < 8.0);

    // 2. Fast 3-pass separable box blur reduces high-frequency energy
    std::vector<uint8_t> checker(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t v = (((x / 4) + (y / 4)) % 2 == 0) ? 240 : 16;
            size_t idx = (static_cast<size_t>(y) * w + x) * 3;
            checker[idx] = checker[idx + 1] = checker[idx + 2] = v;
        }
    }
    std::vector<uint8_t> blurred;
    img::blur_rgb_fast(checker.data(), w, h, 6, blurred);
    CHECK(blurred.size() == checker.size());
    double orig_grad = 0.0, blur_grad = 0.0;
    for (int y = 0; y < h; ++y) {
        for (int x = 1; x < w; ++x) {
            size_t a = (y * w + x) * 3, b = (y * w + x - 1) * 3;
            orig_grad += std::abs(int(checker[a]) - int(checker[b]));
            blur_grad += std::abs(int(blurred[a]) - int(blurred[b]));
        }
    }
    CHECK(blur_grad < orig_grad * 0.25);
    std::cout << "[test_video_pipeline] 3-pass box blur OK (checker grad " << orig_grad << " -> " << blur_grad << ")\n";

    // 3. Alpha refine + green-screen compositing
    std::vector<float> alpha(w * h, 0.0f), prev;
    for (int y = 60; y < 200; ++y) {
        for (int x = 100; x < 220; ++x) alpha[y * w + x] = 1.0f;
    }
    img::refine_alpha(alpha, w, h, prev, 0.5f, 0.25f, 1, 0.4f);
    std::vector<uint8_t> comp;
    img::composite_background(rgb.data(), alpha.data(), w, h, BgMode::Remove, 0.5f, {0, 255, 0}, nullptr, comp);
    CHECK(comp[1] > 200 && comp[0] < 30 && comp[2] < 30);
    std::cout << "[test_video_pipeline] Alpha refine & compositing OK\n";

    // 4. Real YuNet ONNX Runtime inference
    std::filesystem::path yunet_path;
    std::string err;
    if (!download_model("yunet", &yunet_path, &err)) {
        std::cerr << "[test_video_pipeline] download_model(yunet) failed: " << err << "\n";
        return 1;
    }
    std::cout << "[test_video_pipeline] Verified YuNet at " << yunet_path.string() << "\n";

    FaceTracker tracker;
    if (!tracker.init(yunet_path.string(), ProviderPref::Cpu, 0, &err)) {
        std::cerr << "[test_video_pipeline] tracker.init failed: " << err << "\n";
        return 1;
    }
    CHECK(tracker.is_initialized());
    auto dets = tracker.detect(rgb.data(), w, h, 0.3f);
    std::cout << "[test_video_pipeline] YuNet inference executed OK (detections=" << dets.size() << ")\n";

    // 5. Auto-frame, Relight, Enhancement
    FaceDetection fake_face;
    fake_face.x = 120; fake_face.y = 60; fake_face.w = 80; fake_face.h = 95; fake_face.score = 0.99f;
    fake_face.kps[0] = {145, 95}; fake_face.kps[1] = {175, 95};
    std::vector<uint8_t> work = rgb;
    tracker.apply_relight(work, w, h, &fake_face, alpha.data(), 0.7f);
    AppConfig cfg;
    cfg.enhance_enabled = true;
    cfg.lowlight_denoise = 0.3f;
    cfg.skin_smooth = 0.4f;
    cfg.face_enhance = 0.3f;
    cfg.sharpen = 0.3f;
    cfg.vignette = 0.2f;
    cfg.eye_assist_enabled = true;
    tracker.apply_enhancements(work, w, h, &fake_face, cfg);
    CHECK(tracker.eye_status().find("Tracking 2 eyes") != std::string::npos);
    tracker.apply_auto_frame(work, w, h, &fake_face, 1.5f, 0.3f);
    CHECK(work.size() == rgb.size());
    std::cout << "[test_video_pipeline] Auto-frame / Relight / Enhance / Eye Assist OK\n";

    // 6. Full synthetic single-frame pipeline
    std::vector<uint8_t> out;
    std::string ep;
    cfg.bg_mode = BgMode::Blur;
    CHECK(VideoPipeline::run_single_synthetic_frame(cfg, out, 640, 360, &ep));
    CHECK(out.size() == 640 * 360 * 3);
    CHECK(!ep.empty());
    std::cout << "[test_video_pipeline] Synthetic pipeline OK (EP=" << ep << ")\n";

    std::cout << "[test_video_pipeline] PASS\n";
    return 0;
}
