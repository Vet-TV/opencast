#pragma once

#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>

#include "core/config.hpp"

#include <memory>
#include <string>
#include <vector>

namespace opencast {

struct OrtSessionHandle {
    std::unique_ptr<Ort::Session> session;
    std::string active_provider; // "TensorRT", "CUDA", "CPU"
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
};

class OrtLoader {
public:
    static OrtLoader& instance();

    bool ensure_loaded(std::string* err = nullptr);
    bool is_loaded() const;
    std::string loaded_path() const;
    bool has_cuda_provider() const;
    bool has_tensorrt_provider() const;

    Ort::Env& env();

    bool create_session(const std::string& model_path,
                        ProviderPref pref,
                        int gpu_index,
                        int intra_threads,
                        bool allow_spinning,
                        OrtSessionHandle& out,
                        std::string* err = nullptr);

private:
    OrtLoader() = default;
};

} // namespace opencast
