#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace opencast {

struct ModelSpec {
    std::string id;
    std::string display_name;
    std::string category; // "audio", "matting", "face"
    std::string filename;
    std::string license;
    std::string description;
    std::string url;
    std::string sha256;
    uint64_t approx_bytes = 0;
    bool gpl_optional = false;
};

using DownloadProgressFn = std::function<void(uint64_t done_bytes, uint64_t total_bytes, const std::string& status)>;

const std::vector<ModelSpec>& model_catalog();
const ModelSpec* find_model_spec(const std::string& id);

std::filesystem::path model_local_path(const ModelSpec& spec);
std::string sha256_file(const std::filesystem::path& path);
bool verify_model_file(const ModelSpec& spec, const std::filesystem::path& path);
bool is_model_installed(const std::string& id);
bool remove_model(const std::string& id, std::string* err = nullptr);

// Downloads (if missing or corrupt), verifies SHA-256, and atomically installs.
bool download_model(const std::string& id,
                    std::filesystem::path* out_path = nullptr,
                    std::string* err = nullptr,
                    DownloadProgressFn progress = nullptr);

// Downloads and installs ONNX Runtime GPU bundle (CUDA 12 or 13) for thin builds.
bool install_cuda_runtime(int cuda_major,
                          std::string* err = nullptr,
                          DownloadProgressFn progress = nullptr);

} // namespace opencast
