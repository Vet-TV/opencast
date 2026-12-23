#include "audio/deepfilter_engine.hpp"
#include "core/logger.hpp"
#include "core/ort_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace opencast {

DeepFilterEngine::DeepFilterEngine() = default;

DeepFilterEngine::~DeepFilterEngine() {
    delete handle_;
    handle_ = nullptr;
}

bool DeepFilterEngine::init(const std::string& model_path,
                            ProviderPref pref,
                            int gpu_index,
                            std::string* err) {
    delete handle_;
    handle_ = new OrtSessionHandle();
    initialized_ = false;

    // DeepFilterNet3 is tiny (~0.6ms/hop CPU); single-threaded non-spinning avoids wake jitter.
    if (!OrtLoader::instance().create_session(model_path, pref, gpu_index, 1, false, *handle_, err)) {
        delete handle_;
        handle_ = nullptr;
        return false;
    }

    // Dynamically inspect input tensor names and atten_lim_db rank (0-D scalar vs 1-D [1]).
    for (size_t i = 0; i < handle_->input_names.size(); ++i) {
        const auto& n = handle_->input_names[i];
        if (n.find("frame") != std::string::npos || n == "input") {
            in_frame_name_ = n;
        } else if (n.find("state") != std::string::npos) {
            in_state_name_ = n;
        } else if (n.find("atten") != std::string::npos) {
            in_atten_name_ = n;
            auto ti = handle_->session->GetInputTypeInfo(i);
            auto shape = ti.GetTensorTypeAndShapeInfo().GetShape();
            atten_is_1d_ = !shape.empty();
        }
    }

    active_provider_ = handle_->active_provider;
    reset();
    initialized_ = true;
    OC_LOG_INFO("deepfilter", "Initialized DeepFilterNet3 on " + active_provider_ +
                              " (atten_is_1d=" + (atten_is_1d_ ? "true" : "false") + ")");
    return true;
}

void DeepFilterEngine::reset() {
    state_.assign(kStateSize, 0.0f);
    in_buf_.clear();
    in_buf_.reserve(kHopSize * 16);
    // Prime one hop of silence to prevent underruns on arbitrary caller chunk sizes.
    out_buf_.assign(kHopSize, 0.0f);
    out_buf_.reserve(kHopSize * 16);
    for (auto& h : dry_hist_) h.fill(0.0f);
    dry_pos_ = 0;
    last_lsnr_db_ = 0.0f;
}

std::vector<float> DeepFilterEngine::process(const float* samples,
                                             size_t count,
                                             float strength,
                                             float atten_lim_db) {
    if (count == 0) return {};
    if (!initialized_ || !handle_ || !handle_->session) {
        return std::vector<float>(samples, samples + count);
    }

    strength = std::clamp(strength, 0.0f, 1.0f);
    atten_lim_db = std::clamp(atten_lim_db, 0.0f, 100.0f);

    in_buf_.insert(in_buf_.end(), samples, samples + count);

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::array<int64_t, 1> frame_shape{static_cast<int64_t>(kHopSize)};
    std::array<int64_t, 1> state_shape{static_cast<int64_t>(kStateSize)};
    std::array<int64_t, 1> atten_shape_1d{1};

    std::vector<const char*> in_names;
    std::vector<const char*> out_names;
    in_names.reserve(handle_->input_names.size());
    out_names.reserve(handle_->output_names.size());
    for (const auto& s : handle_->input_names) in_names.push_back(s.c_str());
    for (const auto& s : handle_->output_names) out_names.push_back(s.c_str());

    size_t pos = 0;
    while (in_buf_.size() - pos >= kHopSize) {
        float frame[kHopSize];
        std::memcpy(frame, in_buf_.data() + pos, kHopSize * sizeof(float));
        pos += kHopSize;

        float atten_val = atten_lim_db;
        std::vector<Ort::Value> in_tensors;
        in_tensors.reserve(handle_->input_names.size());
        for (const auto& name : handle_->input_names) {
            if (name == in_frame_name_) {
                in_tensors.push_back(Ort::Value::CreateTensor<float>(
                    mem, frame, kHopSize, frame_shape.data(), frame_shape.size()));
            } else if (name == in_state_name_) {
                in_tensors.push_back(Ort::Value::CreateTensor<float>(
                    mem, state_.data(), state_.size(), state_shape.data(), state_shape.size()));
            } else if (name == in_atten_name_) {
                if (atten_is_1d_) {
                    in_tensors.push_back(Ort::Value::CreateTensor<float>(
                        mem, &atten_val, 1, atten_shape_1d.data(), 1));
                } else {
                    in_tensors.push_back(Ort::Value::CreateTensor<float>(
                        mem, &atten_val, 1, nullptr, 0));
                }
            }
        }

        try {
            auto outs = handle_->session->Run(
                Ort::RunOptions{nullptr},
                in_names.data(), in_tensors.data(), in_tensors.size(),
                out_names.data(), out_names.size());

            const float* enh = outs[0].GetTensorData<float>();
            size_t enh_count = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
            if (outs.size() >= 2) {
                const float* new_state = outs[1].GetTensorData<float>();
                size_t st_count = outs[1].GetTensorTypeAndShapeInfo().GetElementCount();
                if (st_count == state_.size()) {
                    std::memcpy(state_.data(), new_state, st_count * sizeof(float));
                }
            }
            if (outs.size() >= 3) {
                const float* lsnr_ptr = outs[2].GetTensorData<float>();
                if (outs[2].GetTensorTypeAndShapeInfo().GetElementCount() >= 1 && std::isfinite(lsnr_ptr[0])) {
                    last_lsnr_db_ = lsnr_ptr[0];
                }
            }

            auto& delayed_dry = dry_hist_[dry_pos_];
            size_t old_size = out_buf_.size();
            out_buf_.resize(old_size + kHopSize);
            for (size_t i = 0; i < kHopSize; ++i) {
                float w = (i < enh_count) ? enh[i] : 0.0f;
                if (!std::isfinite(w)) w = 0.0f;
                float blended = strength * w + (1.0f - strength) * delayed_dry[i];
                out_buf_[old_size + i] = std::clamp(blended, -1.0f, 1.0f);
            }
            std::memcpy(delayed_dry.data(), frame, kHopSize * sizeof(float));
            dry_pos_ = (dry_pos_ + 1) % kModelDelayHops;
        } catch (const std::exception& ex) {
            OC_LOG_WARN("deepfilter", std::string("Inference hop failed: ") + ex.what());
            out_buf_.insert(out_buf_.end(), frame, frame + kHopSize);
        }
    }

    if (pos > 0) {
        in_buf_.erase(in_buf_.begin(), in_buf_.begin() + static_cast<std::ptrdiff_t>(pos));
    }

    if (out_buf_.size() < count) {
        size_t deficit = count - out_buf_.size();
        out_buf_.insert(out_buf_.begin(), deficit, 0.0f);
    }

    std::vector<float> out(out_buf_.begin(), out_buf_.begin() + static_cast<std::ptrdiff_t>(count));
    out_buf_.erase(out_buf_.begin(), out_buf_.begin() + static_cast<std::ptrdiff_t>(count));
    return out;
}

} // namespace opencast
