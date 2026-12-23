#include "video/face_tracker.hpp"
#include "video/image_ops.hpp"
#include "core/logger.hpp"
#include "core/ort_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace opencast {

namespace {
inline uint8_t clamp_u8f(float v) {
    return static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
}

float iou(const FaceDetection& a, const FaceDetection& b) {
    float x1 = std::max(a.x, b.x);
    float y1 = std::max(a.y, b.y);
    float x2 = std::min(a.x + a.w, b.x + b.w);
    float y2 = std::min(a.y + a.h, b.y + b.h);
    float inter = std::max(0.0f, x2 - x1) * std::max(0.0f, y2 - y1);
    float ua = a.w * a.h + b.w * b.h - inter;
    return ua > 0.0f ? inter / ua : 0.0f;
}

std::vector<FaceDetection> nms(std::vector<FaceDetection>& dets, float iou_thr = 0.35f) {
    std::sort(dets.begin(), dets.end(), [](const FaceDetection& a, const FaceDetection& b) {
        return a.score > b.score;
    });
    std::vector<FaceDetection> kept;
    std::vector<bool> suppressed(dets.size(), false);
    for (size_t i = 0; i < dets.size(); ++i) {
        if (suppressed[i]) continue;
        kept.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (!suppressed[j] && iou(dets[i], dets[j]) > iou_thr) {
                suppressed[j] = true;
            }
        }
    }
    return kept;
}
} // namespace

FaceTracker::FaceTracker() = default;

FaceTracker::~FaceTracker() {
    delete handle_;
    handle_ = nullptr;
}

bool FaceTracker::init(const std::string& model_path, ProviderPref pref, int gpu_index, std::string* err) {
    delete handle_;
    handle_ = new OrtSessionHandle();
    initialized_ = false;

    if (!OrtLoader::instance().create_session(model_path, pref, gpu_index, 2, false, *handle_, err)) {
        delete handle_;
        handle_ = nullptr;
        return false;
    }

    if (!handle_->input_names.empty()) {
        auto ti = handle_->session->GetInputTypeInfo(0);
        auto shp = ti.GetTensorTypeAndShapeInfo().GetShape();
        if (shp.size() == 4) {
            if (shp[2] > 0) input_h_ = static_cast<int>(shp[2]);
            if (shp[3] > 0) input_w_ = static_cast<int>(shp[3]);
        }
    }

    active_provider_ = handle_->active_provider;
    initialized_ = true;
    OC_LOG_INFO("face", "Initialized YuNet (" + std::to_string(input_w_) + "x" + std::to_string(input_h_) +
                        ") on " + active_provider_);
    return true;
}

std::vector<FaceDetection> FaceTracker::detect(const uint8_t* rgb, int width, int height, float score_thresh) {
    if (!initialized_ || !handle_ || !handle_->session || !rgb || width <= 0 || height <= 0) {
        return {};
    }

    std::vector<uint8_t> resized;
    img::resize_rgb_bilinear(rgb, width, height, resized, input_w_, input_h_);

    // YuNet expects BGR float32 [1, 3, H, W] in [0, 255].
    size_t hw = static_cast<size_t>(input_w_) * static_cast<size_t>(input_h_);
    std::vector<float> tensor(3 * hw);
    for (size_t i = 0; i < hw; ++i) {
        tensor[0 * hw + i] = static_cast<float>(resized[i * 3 + 2]); // B
        tensor[1 * hw + i] = static_cast<float>(resized[i * 3 + 1]); // G
        tensor[2 * hw + i] = static_cast<float>(resized[i * 3 + 0]); // R
    }

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<int64_t, 4> shape{1, 3, input_h_, input_w_};
    Ort::Value in_val = Ort::Value::CreateTensor<float>(mem, tensor.data(), tensor.size(), shape.data(), 4);

    const char* in_name = handle_->input_names[0].c_str();
    std::vector<const char*> out_names;
    for (const auto& n : handle_->output_names) out_names.push_back(n.c_str());

    std::vector<FaceDetection> dets;
    try {
        auto outs = handle_->session->Run(Ort::RunOptions{nullptr},
                                          &in_name, &in_val, 1,
                                          out_names.data(), out_names.size());

        auto find_out = [&](const std::string& target) -> const Ort::Value* {
            for (size_t i = 0; i < handle_->output_names.size() && i < outs.size(); ++i) {
                if (handle_->output_names[i] == target) return &outs[i];
            }
            return nullptr;
        };

        float sx = static_cast<float>(width) / static_cast<float>(input_w_);
        float sy = static_cast<float>(height) / static_cast<float>(input_h_);

        // Multi-stride decoding (8, 16, 32) matching OpenCV Zoo YuNet 2023mar output layout.
        const int strides[3] = {8, 16, 32};
        for (int stride : strides) {
            std::string s = std::to_string(stride);
            const Ort::Value* cls_v = find_out("cls_" + s);
            const Ort::Value* obj_v = find_out("obj_" + s);
            const Ort::Value* bbox_v = find_out("bbox_" + s);
            const Ort::Value* kps_v = find_out("kps_" + s);
            if (!cls_v || !obj_v || !bbox_v || !kps_v) continue;

            const float* cls = cls_v->GetTensorData<float>();
            const float* obj = obj_v->GetTensorData<float>();
            const float* bbox = bbox_v->GetTensorData<float>();
            const float* kps = kps_v->GetTensorData<float>();

            int cols = input_w_ / stride;
            int rows = input_h_ / stride;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    int idx = r * cols + c;
                    float cs = std::clamp(cls[idx], 0.0f, 1.0f);
                    float os = std::clamp(obj[idx], 0.0f, 1.0f);
                    float score = std::sqrt(cs * os);
                    if (score < score_thresh) continue;

                    float cx = (static_cast<float>(c) + bbox[idx * 4 + 0]) * stride;
                    float cy = (static_cast<float>(r) + bbox[idx * 4 + 1]) * stride;
                    float bw = std::exp(bbox[idx * 4 + 2]) * stride;
                    float bh = std::exp(bbox[idx * 4 + 3]) * stride;

                    FaceDetection d;
                    d.x = (cx - bw * 0.5f) * sx;
                    d.y = (cy - bh * 0.5f) * sy;
                    d.w = bw * sx;
                    d.h = bh * sy;
                    d.score = score;
                    for (int k = 0; k < 5; ++k) {
                        d.kps[k][0] = (static_cast<float>(c) + kps[idx * 10 + k * 2 + 0]) * stride * sx;
                        d.kps[k][1] = (static_cast<float>(r) + kps[idx * 10 + k * 2 + 1]) * stride * sy;
                    }
                    dets.push_back(d);
                }
            }
        }
    } catch (const std::exception& ex) {
        OC_LOG_WARN("face", std::string("YuNet detect failed: ") + ex.what());
        return {};
    }

    return nms(dets, 0.35f);
}

void FaceTracker::apply_auto_frame(std::vector<uint8_t>& rgb, int width, int height,
                                   const FaceDetection* face, float zoom, float speed) {
    float target_cx = 0.5f;
    float target_cy = 0.5f;
    float target_zoom = 1.0f;
    if (face) {
        target_cx = std::clamp((face->x + face->w * 0.5f) / width, 0.0f, 1.0f);
        target_cy = std::clamp((face->y + face->h * 0.45f) / height, 0.0f, 1.0f);
        target_zoom = std::clamp(zoom, 1.12f, 2.5f);
    }

    if (!af_init_) {
        af_cx_ = target_cx;
        af_cy_ = target_cy;
        af_zoom_ = target_zoom;
        af_init_ = true;
    } else {
        float s = std::clamp(speed, 0.02f, 0.6f);
        // Small deadband prevents subtle webcam micro-jitter.
        if (std::fabs(target_cx - af_cx_) > 0.015f) af_cx_ += (target_cx - af_cx_) * s;
        if (std::fabs(target_cy - af_cy_) > 0.015f) af_cy_ += (target_cy - af_cy_) * s;
        if (std::fabs(target_zoom - af_zoom_) > 0.01f) af_zoom_ += (target_zoom - af_zoom_) * s;
    }

    if (af_zoom_ <= 1.01f) return;

    int cw = std::clamp(static_cast<int>(width / af_zoom_), 64, width);
    int ch = std::clamp(static_cast<int>(height / af_zoom_), 64, height);
    int x0 = std::clamp(static_cast<int>(af_cx_ * width - cw * 0.5f), 0, width - cw);
    int y0 = std::clamp(static_cast<int>(af_cy_ * height - ch * 0.5f), 0, height - ch);

    std::vector<uint8_t> crop(static_cast<size_t>(cw) * static_cast<size_t>(ch) * 3);
    for (int y = 0; y < ch; ++y) {
        std::memcpy(crop.data() + static_cast<size_t>(y) * cw * 3,
                    rgb.data() + (static_cast<size_t>(y + y0) * width + x0) * 3,
                    static_cast<size_t>(cw) * 3);
    }
    img::resize_rgb_bilinear(crop.data(), cw, ch, rgb, width, height);
}

void FaceTracker::apply_relight(std::vector<uint8_t>& rgb, int width, int height,
                                const FaceDetection* face, const float* alpha, float intensity) {
    if (intensity <= 0.005f) return;

    // Estimate background luminance & warmth (sampled every 4th pixel for speed).
    double bg_luma = 0.0, bg_r = 0.0, bg_b = 0.0;
    size_t bg_n = 0;
    for (int y = 0; y < height; y += 4) {
        for (int x = 0; x < width; x += 4) {
            size_t idx = static_cast<size_t>(y) * width + x;
            if (alpha && alpha[idx] > 0.4f) continue;
            float r = rgb[idx * 3 + 0];
            float g = rgb[idx * 3 + 1];
            float b = rgb[idx * 3 + 2];
            bg_luma += 0.299 * r + 0.587 * g + 0.114 * b;
            bg_r += r;
            bg_b += b;
            ++bg_n;
        }
    }
    float avg_bg_luma = bg_n ? static_cast<float>(bg_luma / bg_n) : 128.0f;
    float warmth = bg_n ? std::clamp(static_cast<float>((bg_r - bg_b) / (bg_n * 255.0)), -0.3f, 0.3f) : 0.0f;

    float fcx = face ? (face->x + face->w * 0.5f) : width * 0.5f;
    float fcy = face ? (face->y + face->h * 0.5f) : height * 0.44f;
    float frx = face ? std::max(face->w * 0.72f, 40.0f) : width * 0.18f;
    float fry = face ? std::max(face->h * 0.80f, 50.0f) : height * 0.28f;

    int x1 = std::max(0, static_cast<int>(fcx - frx * 1.3f));
    int x2 = std::min(width, static_cast<int>(fcx + frx * 1.3f));
    int y1 = std::max(0, static_cast<int>(fcy - fry * 1.3f));
    int y2 = std::min(height, static_cast<int>(fcy + fry * 1.3f));

    double face_luma = 0.0;
    size_t face_n = 0;
    for (int y = y1; y < y2; y += 2) {
        for (int x = x1; x < x2; x += 2) {
            size_t idx = static_cast<size_t>(y) * width + x;
            face_luma += 0.299 * rgb[idx * 3 + 0] + 0.587 * rgb[idx * 3 + 1] + 0.114 * rgb[idx * 3 + 2];
            ++face_n;
        }
    }
    float avg_face_luma = face_n ? static_cast<float>(face_luma / face_n) : 128.0f;
    // Only lift underlit faces relative to target studio brightness (~138) / scene brightness.
    float target = std::clamp(std::max(125.0f, avg_bg_luma * 1.1f), 115.0f, 175.0f);
    float lift = std::max(0.0f, (target - avg_face_luma) / 255.0f) * intensity * 1.65f + intensity * 0.12f;

    for (int y = y1; y < y2; ++y) {
        float dy = (y - fcy) / fry;
        for (int x = x1; x < x2; ++x) {
            float dx = (x - fcx) / frx;
            float d2 = dx * dx + dy * dy;
            if (d2 >= 1.6f) continue;
            float w = std::exp(-d2 * 1.8f);
            uint8_t* p = rgb.data() + (static_cast<size_t>(y) * width + x) * 3;
            float add = lift * w * 255.0f;
            float r = p[0] + add * (1.0f + warmth * 0.6f);
            float g = p[1] + add;
            float b = p[2] + add * (1.0f - warmth * 0.6f);
            p[0] = clamp_u8f(r);
            p[1] = clamp_u8f(g);
            p[2] = clamp_u8f(b);
        }
    }
}

void FaceTracker::apply_enhancements(std::vector<uint8_t>& rgb, int width, int height,
                                     const FaceDetection* face, const AppConfig& cfg) {
    size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

    // 1. Motion-aware temporal low-light denoise
    if (cfg.enhance_enabled && cfg.lowlight_denoise > 0.01f) {
        if (prev_frame_.size() == rgb.size()) {
            float strength = std::clamp(cfg.lowlight_denoise, 0.0f, 0.85f);
            float motion_thr = 16.0f + (1.0f - strength) * 14.0f;
            for (size_t i = 0; i < pixels; ++i) {
                int diff = std::abs(int(rgb[i * 3 + 0]) - int(prev_frame_[i * 3 + 0])) +
                           std::abs(int(rgb[i * 3 + 1]) - int(prev_frame_[i * 3 + 1])) +
                           std::abs(int(rgb[i * 3 + 2]) - int(prev_frame_[i * 3 + 2]));
                if (diff < motion_thr * 3.0f) {
                    float blend = strength * (1.0f - static_cast<float>(diff) / (motion_thr * 3.0f));
                    for (int c = 0; c < 3; ++c) {
                        float v = rgb[i * 3 + c] * (1.0f - blend) + prev_frame_[i * 3 + c] * blend;
                        rgb[i * 3 + c] = clamp_u8f(v);
                    }
                }
            }
        }
        prev_frame_ = rgb;
    }

    // 2. Edge-preserving face skin smoothing + brightness/contrast/warmth
    if (cfg.enhance_enabled && (cfg.skin_smooth > 0.01f || cfg.face_enhance > 0.01f)) {
        std::vector<uint8_t> soft;
        if (cfg.skin_smooth > 0.01f) {
            img::blur_rgb_fast(rgb.data(), width, height, 2, soft);
        }
        float fcx = face ? (face->x + face->w * 0.5f) : width * 0.5f;
        float fcy = face ? (face->y + face->h * 0.5f) : height * 0.44f;
        float frx = face ? std::max(face->w * 0.55f, 30.0f) : width * 0.14f;
        float fry = face ? std::max(face->h * 0.65f, 40.0f) : height * 0.22f;

        int x1 = std::max(0, static_cast<int>(fcx - frx * 1.2f));
        int x2 = std::min(width, static_cast<int>(fcx + frx * 1.2f));
        int y1 = std::max(0, static_cast<int>(fcy - fry * 1.2f));
        int y2 = std::min(height, static_cast<int>(fcy + fry * 1.2f));

        for (int y = y1; y < y2; ++y) {
            float dy = (y - fcy) / fry;
            for (int x = x1; x < x2; ++x) {
                float dx = (x - fcx) / frx;
                float d2 = dx * dx + dy * dy;
                if (d2 >= 1.25f) continue;
                float mask = std::clamp(1.0f - d2 * 0.8f, 0.0f, 1.0f);
                size_t idx = (static_cast<size_t>(y) * width + x) * 3;
                float r = rgb[idx + 0], g = rgb[idx + 1], b = rgb[idx + 2];
                if (!soft.empty()) {
                    float sr = soft[idx + 0], sg = soft[idx + 1], sb = soft[idx + 2];
                    float edge = (std::fabs(r - sr) + std::fabs(g - sg) + std::fabs(b - sb)) / 3.0f;
                    // Preserve eyes/lips/hair edges by reducing blend when local delta is large.
                    float edge_keep = std::clamp(1.0f - edge / 26.0f, 0.0f, 1.0f);
                    float w = cfg.skin_smooth * mask * edge_keep * 0.72f;
                    r = r * (1.0f - w) + sr * w;
                    g = g * (1.0f - w) + sg * w;
                    b = b * (1.0f - w) + sb * w;
                }
                if (cfg.face_enhance > 0.01f) {
                    float e = cfg.face_enhance * mask;
                    float contrast = 1.0f + e * 0.14f;
                    r = (r - 128.0f) * contrast + 128.0f + e * 10.0f;
                    g = (g - 128.0f) * contrast + 128.0f + e * 7.0f;
                    b = (b - 128.0f) * contrast + 128.0f + e * 3.0f;
                }
                rgb[idx + 0] = clamp_u8f(r);
                rgb[idx + 1] = clamp_u8f(g);
                rgb[idx + 2] = clamp_u8f(b);
            }
        }
    }

    // 3. Unsharp mask sharpening
    if (cfg.enhance_enabled && cfg.sharpen > 0.01f) {
        std::vector<uint8_t> blurred;
        img::blur_rgb_fast(rgb.data(), width, height, 1, blurred);
        float amt = cfg.sharpen * 0.9f;
        for (size_t i = 0; i < rgb.size(); ++i) {
            float v = static_cast<float>(rgb[i]) + amt * (static_cast<float>(rgb[i]) - static_cast<float>(blurred[i]));
            rgb[i] = clamp_u8f(v);
        }
    }

    // 4. Subtle studio vignette
    if (cfg.enhance_enabled && cfg.vignette > 0.01f) {
        float strength = cfg.vignette * 0.55f;
        for (int y = 0; y < height; ++y) {
            float ny = (static_cast<float>(y) / height) * 2.0f - 1.0f;
            for (int x = 0; x < width; ++x) {
                float nx = (static_cast<float>(x) / width) * 2.0f - 1.0f;
                float d2 = nx * nx + ny * ny;
                float att = std::clamp(1.0f - d2 * strength * 0.45f, 0.35f, 1.0f);
                uint8_t* p = rgb.data() + (static_cast<size_t>(y) * width + x) * 3;
                p[0] = clamp_u8f(p[0] * att);
                p[1] = clamp_u8f(p[1] * att);
                p[2] = clamp_u8f(p[2] * att);
            }
        }
    }

    // 5. Eye-region clarity & gaze assist (tracks YuNet eye landmarks)
    if (!cfg.eye_assist_enabled) {
        eye_status_ = "Disabled";
    } else if (!face) {
        eye_status_ = initialized_ ? "No face detected" : "Download YuNet model to enable";
    } else {
        float amt = std::clamp(cfg.eye_assist_intensity, 0.0f, 1.0f);
        float eye_rad = std::max(8.0f, face->w * 0.11f);
        for (int k = 0; k < 2; ++k) {
            float ex = face->kps[k][0];
            float ey = face->kps[k][1];
            int x1 = std::max(0, static_cast<int>(ex - eye_rad));
            int x2 = std::min(width, static_cast<int>(ex + eye_rad));
            int y1 = std::max(0, static_cast<int>(ey - eye_rad * 0.65f));
            int y2 = std::min(height, static_cast<int>(ey + eye_rad * 0.65f));
            for (int y = y1; y < y2; ++y) {
                for (int x = x1; x < x2; ++x) {
                    float dx = (x - ex) / eye_rad;
                    float dy = (y - ey) / (eye_rad * 0.65f);
                    float d2 = dx * dx + dy * dy;
                    if (d2 >= 1.0f) continue;
                    float w = (1.0f - d2) * amt;
                    uint8_t* p = rgb.data() + (static_cast<size_t>(y) * width + x) * 3;
                    float luma = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
                    // Boost iris/sclera micro-contrast and subtle catchlight lift
                    float c = 1.0f + w * 0.35f;
                    float lift = (luma > 130.0f) ? (w * 14.0f) : 0.0f;
                    p[0] = clamp_u8f((p[0] - 110.0f) * c + 110.0f + lift);
                    p[1] = clamp_u8f((p[1] - 110.0f) * c + 110.0f + lift);
                    p[2] = clamp_u8f((p[2] - 110.0f) * c + 110.0f + lift);
                }
            }
        }
        eye_status_ = "Tracking 2 eyes (clarity assist)";
    }
}

} // namespace opencast
