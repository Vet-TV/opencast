#include "video/matting_engine.hpp"
#include "video/image_ops.hpp"
#include "core/logger.hpp"
#include "core/ort_loader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace opencast {

namespace {
int preset_skip_interval(PerfPreset preset, bool is_rvm) {
    switch (preset) {
        case PerfPreset::Ultra:       return 1;
        case PerfPreset::Quality:     return 1;
        case PerfPreset::Balanced:    return is_rvm ? 1 : 2;
        case PerfPreset::Performance: return is_rvm ? 1 : 2;
        case PerfPreset::CpuBalanced: return 2;
        case PerfPreset::CpuLight:    return 3;
    }
    return 1;
}

float rvm_downsample_for_preset(PerfPreset preset) {
    switch (preset) {
        case PerfPreset::Ultra:       return 0.5f;
        case PerfPreset::Quality:     return 0.375f;
        case PerfPreset::Balanced:    return 0.375f;
        case PerfPreset::Performance: return 0.25f;
        case PerfPreset::CpuBalanced: return 0.25f;
        case PerfPreset::CpuLight:    return 0.20f;
    }
    return 0.375f;
}
} // namespace

MattingEngine::MattingEngine() = default;

MattingEngine::~MattingEngine() {
    delete handle_;
    handle_ = nullptr;
}

bool MattingEngine::init(const std::string& model_id,
                         const std::string& model_path,
                         ProviderPref pref,
                         int gpu_index,
                         std::string* err) {
    delete handle_;
    handle_ = new OrtSessionHandle();
    initialized_ = false;
    model_id_ = model_id;
    is_rvm_ = (model_id.rfind("rvm", 0) == 0);

    ProviderPref chosen_pref = pref;
    if (!OrtLoader::instance().create_session(model_path, chosen_pref, gpu_index, 0, true, *handle_, err)) {
        delete handle_;
        handle_ = nullptr;
        return false;
    }
    active_provider_ = handle_->active_provider;
    reset_state();
    initialized_ = true;
    OC_LOG_INFO("matting", "Initialized " + model_id_ + " on " + active_provider_);
    return true;
}

void MattingEngine::reset_state() {
    for (int i = 0; i < 4; ++i) {
        r_data_[i] = {0.0f};
        r_shape_[i] = {1, 1, 1, 1};
    }
    frame_counter_ = 0;
    cached_alpha_.clear();
    cached_w_ = cached_h_ = 0;
}

bool MattingEngine::infer_alpha(const uint8_t* rgb, int width, int height,
                                PerfPreset preset, std::vector<float>& alpha_out, std::string* err) {
    if (!initialized_ || !handle_ || !handle_->session || !rgb || width <= 0 || height <= 0) {
        if (err) *err = "MattingEngine not initialized";
        return false;
    }

    int skip = preset_skip_interval(preset, is_rvm_);
    if (skip > 1 && (frame_counter_ % static_cast<uint64_t>(skip) != 0) &&
        cached_w_ == width && cached_h_ == height && !cached_alpha_.empty()) {
        alpha_out = cached_alpha_;
        ++frame_counter_;
        return true;
    }
    ++frame_counter_;

    bool ok = is_rvm_
        ? infer_rvm(rgb, width, height, rvm_downsample_for_preset(preset), alpha_out)
        : infer_single_frame(rgb, width, height, alpha_out);

    if (ok) {
        cached_alpha_ = alpha_out;
        cached_w_ = width;
        cached_h_ = height;
    } else if (err) {
        *err = "Matting inference failed";
    }
    return ok;
}

bool MattingEngine::infer_rvm(const uint8_t* rgb, int width, int height,
                              float downsample, std::vector<float>& alpha_out) {
    size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<float> src_nchw(3 * hw);
    for (size_t i = 0; i < hw; ++i) {
        src_nchw[0 * hw + i] = rgb[i * 3 + 0] * (1.0f / 255.0f);
        src_nchw[1 * hw + i] = rgb[i * 3 + 1] * (1.0f / 255.0f);
        src_nchw[2 * hw + i] = rgb[i * 3 + 2] * (1.0f / 255.0f);
    }

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<int64_t, 4> src_shape{1, 3, height, width};
    std::array<int64_t, 1> ds_shape{1};
    float ds = std::clamp(downsample, 0.15f, 1.0f);

    std::vector<const char*> in_names;
    std::vector<const char*> out_names;
    for (const auto& n : handle_->input_names) in_names.push_back(n.c_str());
    for (const auto& n : handle_->output_names) out_names.push_back(n.c_str());

    std::vector<Ort::Value> inputs;
    inputs.reserve(handle_->input_names.size());
    for (const auto& n : handle_->input_names) {
        if (n == "src") {
            inputs.push_back(Ort::Value::CreateTensor<float>(mem, src_nchw.data(), src_nchw.size(), src_shape.data(), 4));
        } else if (n == "r1i") {
            inputs.push_back(Ort::Value::CreateTensor<float>(mem, r_data_[0].data(), r_data_[0].size(), r_shape_[0].data(), r_shape_[0].size()));
        } else if (n == "r2i") {
            inputs.push_back(Ort::Value::CreateTensor<float>(mem, r_data_[1].data(), r_data_[1].size(), r_shape_[1].data(), r_shape_[1].size()));
        } else if (n == "r3i") {
            inputs.push_back(Ort::Value::CreateTensor<float>(mem, r_data_[2].data(), r_data_[2].size(), r_shape_[2].data(), r_shape_[2].size()));
        } else if (n == "r4i") {
            inputs.push_back(Ort::Value::CreateTensor<float>(mem, r_data_[3].data(), r_data_[3].size(), r_shape_[3].data(), r_shape_[3].size()));
        } else if (n == "downsample_ratio") {
            inputs.push_back(Ort::Value::CreateTensor<float>(mem, &ds, 1, ds_shape.data(), 1));
        }
    }

    try {
        auto outs = handle_->session->Run(Ort::RunOptions{nullptr},
                                          in_names.data(), inputs.data(), inputs.size(),
                                          out_names.data(), out_names.size());
        bool got_pha = false;
        for (size_t i = 0; i < handle_->output_names.size() && i < outs.size(); ++i) {
            const auto& name = handle_->output_names[i];
            auto info = outs[i].GetTensorTypeAndShapeInfo();
            const float* ptr = outs[i].GetTensorData<float>();
            size_t cnt = info.GetElementCount();
            if (name == "pha") {
                alpha_out.assign(ptr, ptr + std::min(cnt, hw));
                if (alpha_out.size() < hw) alpha_out.resize(hw, 0.0f);
                got_pha = true;
            } else if (name == "r1o" || name == "r2o" || name == "r3o" || name == "r4o") {
                int idx = name[1] - '1';
                r_shape_[idx] = info.GetShape();
                r_data_[idx].assign(ptr, ptr + cnt);
            }
        }
        return got_pha;
    } catch (const std::exception& ex) {
        OC_LOG_WARN("matting", std::string("RVM run failed: ") + ex.what());
        return false;
    }
}

bool MattingEngine::infer_single_frame(const uint8_t* rgb, int width, int height,
                                       std::vector<float>& alpha_out) {
    bool is_birefnet = (model_id_.find("birefnet") != std::string::npos);
    int in_size = 1024;
    if (!handle_->input_names.empty()) {
        auto ti = handle_->session->GetInputTypeInfo(0);
        auto shp = ti.GetTensorTypeAndShapeInfo().GetShape();
        if (shp.size() == 4 && shp[2] > 0 && shp[3] > 0 && shp[2] == shp[3]) {
            in_size = static_cast<int>(shp[2]);
        }
    }

    std::vector<uint8_t> resized;
    img::resize_rgb_bilinear(rgb, width, height, resized, in_size, in_size);

    size_t hw = static_cast<size_t>(in_size) * static_cast<size_t>(in_size);
    std::vector<float> tensor(3 * hw);
    const float mean[3] = {is_birefnet ? 0.485f : 0.5f, is_birefnet ? 0.456f : 0.5f, is_birefnet ? 0.406f : 0.5f};
    const float stdv[3] = {is_birefnet ? 0.229f : 1.0f, is_birefnet ? 0.224f : 1.0f, is_birefnet ? 0.225f : 1.0f};
    for (size_t i = 0; i < hw; ++i) {
        for (int c = 0; c < 3; ++c) {
            tensor[c * hw + i] = (resized[i * 3 + c] * (1.0f / 255.0f) - mean[c]) / stdv[c];
        }
    }

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<int64_t, 4> shape{1, 3, in_size, in_size};
    Ort::Value in_val = Ort::Value::CreateTensor<float>(mem, tensor.data(), tensor.size(), shape.data(), 4);

    const char* in_name = handle_->input_names[0].c_str();
    const char* out_name = handle_->output_names[0].c_str();

    try {
        auto outs = handle_->session->Run(Ort::RunOptions{nullptr}, &in_name, &in_val, 1, &out_name, 1);
        const float* data = outs[0].GetTensorData<float>();
        size_t cnt = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
        if (cnt < hw) return false;

        std::vector<float> mask(hw);
        float min_v = data[0], max_v = data[0];
        for (size_t i = 0; i < hw; ++i) {
            float v = data[i];
            if (is_birefnet) {
                v = 1.0f / (1.0f + std::exp(-std::clamp(v, -16.0f, 16.0f)));
            }
            mask[i] = v;
            min_v = std::min(min_v, v);
            max_v = std::max(max_v, v);
        }
        if (!is_birefnet && max_v > min_v + 1e-5f) {
            float inv = 1.0f / (max_v - min_v);
            for (float& v : mask) v = std::clamp((v - min_v) * inv, 0.0f, 1.0f);
        }
        img::resize_gray_bilinear(mask.data(), in_size, in_size, alpha_out, width, height);
        return true;
    } catch (const std::exception& ex) {
        OC_LOG_WARN("matting", std::string("Single-frame matting failed: ") + ex.what());
        return false;
    }
}

} // namespace opencast
