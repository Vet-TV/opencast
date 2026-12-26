#include "core/model_registry.hpp"
#include "core/config.hpp"
#include "core/logger.hpp"

#include <openssl/evp.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace opencast {

namespace {
constexpr uint64_t kMaxModelBytes = 1024ULL * 1024ULL * 1024ULL; // 1 GiB

bool is_valid_sha256(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) return false;
    }
    return true;
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool exec_wait(const std::vector<std::string>& args, int* exit_code = nullptr) {
    if (args.empty()) return false;
    pid_t pid = ::fork();
    if (pid < 0) return false;
    if (pid == 0) {
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (exit_code) *exit_code = code;
    return true;
}

bool download_https_to_file(const std::string& url,
                            const std::filesystem::path& dest,
                            uint64_t max_bytes,
                            std::string* err,
                            DownloadProgressFn progress) {
    if (url.rfind("https://", 0) != 0) {
        if (err) *err = "Refusing non-HTTPS download URL: " + url;
        return false;
    }

    int pid = ::fork();
    if (pid < 0) {
        if (err) *err = "fork() failed";
        return false;
    }
    if (pid == 0) {
        std::vector<std::string> args = {
            "curl", "-fsSL", "--connect-timeout", "20", "--max-time", "600",
            "--retry", "2", "-o", dest.string(), url
        };
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execvp("curl", argv.data());
        ::_exit(127);
    }

    int status = 0;
    for (;;) {
        pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) break;
        if (w < 0 && errno != EINTR) {
            if (err) *err = "waitpid() failed";
            return false;
        }
        if (progress) {
            std::error_code ec;
            uint64_t sz = std::filesystem::exists(dest, ec) ? std::filesystem::file_size(dest, ec) : 0;
            progress(sz, 0, "Downloading...");
        }
        ::usleep(200000);
    }

    int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (code != 0) {
        if (err) *err = "curl failed with exit code " + std::to_string(code);
        return false;
    }
    std::error_code ec;
    uint64_t final_size = std::filesystem::file_size(dest, ec);
    if (ec || final_size == 0 || final_size > max_bytes) {
        if (err) *err = "Downloaded file size invalid (" + std::to_string(final_size) + " bytes)";
        return false;
    }
    if (progress) progress(final_size, final_size, "Downloaded");
    return true;
}

} // namespace

const std::vector<ModelSpec>& model_catalog() {
    static const std::vector<ModelSpec> kCatalog = {
        {
            "deepfilternet3",
            "DeepFilterNet3 (48 kHz Audio)",
            "audio",
            "deepfilternet3_streaming.onnx",
            "MIT / Apache-2.0",
            "Streaming full-band speech noise removal (torchDF export, 3-hop lookahead).",
            "https://raw.githubusercontent.com/yuyun2000/SpeechDenoiser/9a1f069f562089c2f56008a8ecd897fa981fbc50/48k/denoiser_model.onnx",
            "fe5eb64fa2e4154c83f8e4935e82871c850c154387ee892e0ab65fe179e7d8c9",
            8ULL * 1024ULL * 1024ULL,
            false,
        },
        {
            "yunet",
            "YuNet Face Detector",
            "face",
            "face_detection_yunet_2023mar.onnx",
            "MIT",
            "Fast face & 5-point landmark tracker for Auto-Frame, Relighting, and Enhance.",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
            232589ULL,
            false,
        },
        {
            "isnet",
            "IS-Net (General Objects)",
            "matting",
            "isnet-general-use.onnx",
            "Apache-2.0",
            "High-precision general foreground segmentation (1024x1024).",
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx",
            "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
            178ULL * 1024ULL * 1024ULL,
            false,
        },
        {
            "birefnet",
            "BiRefNet (Best Quality)",
            "matting",
            "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
            "MIT",
            "Highest-quality matting edges (best on RTX GPUs with 8+ GB VRAM).",
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx",
            "5600024376f572a557870a5eb0afb1e5961636bef4e1e22132025467d0f03333",
            224ULL * 1024ULL * 1024ULL,
            false,
        },
        {
            "rvm_mobile",
            "RVM MobileNetV3 (Optional GPL-3.0)",
            "matting",
            "rvm_mobilenetv3_fp32.onnx",
            "GPL-3.0",
            "Fast recurrent person matting with temporal consistency.",
            "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
            "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828",
            15ULL * 1024ULL * 1024ULL,
            true,
        },
        {
            "rvm_resnet",
            "RVM ResNet50 (Optional GPL-3.0)",
            "matting",
            "rvm_resnet50_fp32.onnx",
            "GPL-3.0",
            "Detailed recurrent person matting with strong hair-edge stability.",
            "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx",
            "25db300fcb6ee27f941a1b52c97856e8d1f13c7f35817f81a612f89af0e8a85c",
            108ULL * 1024ULL * 1024ULL,
            true,
        },
    };
    return kCatalog;
}

const ModelSpec* find_model_spec(const std::string& id) {
    for (const auto& m : model_catalog()) {
        if (m.id == id) return &m;
    }
    return nullptr;
}

std::filesystem::path model_local_path(const ModelSpec& spec) {
    return paths::models_dir() / spec.filename;
}

std::string sha256_file(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return {};

    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return {};
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1) {
        EVP_MD_CTX_free(ctx);
        return {};
    }

    char buf[65536];
    while (ifs.good()) {
        ifs.read(buf, sizeof(buf));
        std::streamsize n = ifs.gcount();
        if (n > 0) {
            if (EVP_DigestUpdate(ctx, buf, static_cast<size_t>(n)) != 1) {
                EVP_MD_CTX_free(ctx);
                return {};
            }
        }
    }
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int hash_len = 0;
    if (EVP_DigestFinal_ex(ctx, hash, &hash_len) != 1) {
        EVP_MD_CTX_free(ctx);
        return {};
    }
    EVP_MD_CTX_free(ctx);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(hash_len * 2);
    for (unsigned int i = 0; i < hash_len; ++i) {
        out.push_back(kHex[(hash[i] >> 4) & 0x0f]);
        out.push_back(kHex[hash[i] & 0x0f]);
    }
    return out;
}

bool verify_model_file(const ModelSpec& spec, const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) return false;
    if (!is_valid_sha256(spec.sha256)) return false;
    return sha256_file(path) == to_lower(spec.sha256);
}

bool is_model_installed(const std::string& id) {
    const auto* spec = find_model_spec(id);
    if (!spec) return false;
    auto target = model_local_path(*spec);
    std::error_code ec;
    if (std::filesystem::is_regular_file(target, ec) && std::filesystem::file_size(target, ec) > 0) {
        return true;
    }
    // Also check bundled models directory next to executable
    auto bundled = paths::executable_dir() / ".." / "share" / "opencast" / "models" / spec->filename;
    return std::filesystem::is_regular_file(bundled, ec) && std::filesystem::file_size(bundled, ec) > 0;
}

bool remove_model(const std::string& id, std::string* err) {
    const auto* spec = find_model_spec(id);
    if (!spec) {
        if (err) *err = "Unknown model ID: " + id;
        return false;
    }
    auto target = model_local_path(*spec);
    std::error_code ec;
    if (std::filesystem::exists(target, ec)) {
        std::filesystem::remove(target, ec);
        if (ec) {
            if (err) *err = "Failed to remove model: " + ec.message();
            return false;
        }
    }
    return true;
}

bool download_model(const std::string& id,
                    std::filesystem::path* out_path,
                    std::string* err,
                    DownloadProgressFn progress) {
    const auto* spec = find_model_spec(id);
    if (!spec) {
        if (err) *err = "Unknown model ID: " + id;
        return false;
    }

    auto bundled = paths::executable_dir() / ".." / "share" / "opencast" / "models" / spec->filename;
    if (verify_model_file(*spec, bundled)) {
        if (out_path) *out_path = bundled;
        return true;
    }

    auto target = model_local_path(*spec);
    if (verify_model_file(*spec, target)) {
        if (out_path) *out_path = target;
        return true;
    }

    std::error_code ec;
    std::filesystem::create_directories(target.parent_path(), ec);
    if (ec) {
        if (err) *err = "Failed to create models dir: " + ec.message();
        return false;
    }
    ::chmod(target.parent_path().c_str(), 0700);

    auto tmp = target;
    tmp += ".part." + std::to_string(::getpid());
    std::filesystem::remove(tmp, ec);

    OC_LOG_INFO("models", "Downloading " + spec->id + " from " + spec->url);
    if (progress) progress(0, spec->approx_bytes, "Downloading " + spec->filename);

    std::string dl_err;
    if (!download_https_to_file(spec->url, tmp, kMaxModelBytes, &dl_err, progress)) {
        std::filesystem::remove(tmp, ec);
        if (err) *err = dl_err;
        OC_LOG_ERROR("models", "Download failed for " + spec->id + ": " + dl_err);
        return false;
    }

    if (progress) progress(spec->approx_bytes, spec->approx_bytes, "Verifying SHA-256...");
    std::string actual = sha256_file(tmp);
    if (actual != to_lower(spec->sha256)) {
        std::filesystem::remove(tmp, ec);
        std::string msg = "SHA-256 mismatch for " + spec->filename +
                          " (expected " + spec->sha256 + ", got " + actual + ")";
        if (err) *err = msg;
        OC_LOG_ERROR("models", msg);
        return false;
    }

    std::filesystem::rename(tmp, target, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        if (err) *err = "Failed to move verified model: " + ec.message();
        return false;
    }
    ::chmod(target.c_str(), 0600);
    OC_LOG_INFO("models", "Verified and installed " + spec->id + " at " + target.string());
    if (out_path) *out_path = target;
    if (progress) progress(spec->approx_bytes, spec->approx_bytes, "Ready");
    return true;
}

bool install_cuda_runtime(int cuda_major, std::string* err, DownloadProgressFn progress) {
    (void)cuda_major;
    const std::string ort_ver = "1.24.4";
    const char* force13 = std::getenv("OPENCAST_FORCE_CUDA13");
    bool use_cuda13 = (force13 && std::string(force13) == "1");
    std::string url = use_cuda13
        ? "https://github.com/microsoft/onnxruntime/releases/download/v" + ort_ver +
              "/onnxruntime-linux-x64-gpu_cuda13-" + ort_ver + ".tgz"
        : "https://github.com/microsoft/onnxruntime/releases/download/v" + ort_ver +
              "/onnxruntime-linux-x64-gpu-" + ort_ver + ".tgz";

    auto base = paths::cuda_runtime_dir();
    auto tmp_dir = base.parent_path() / ("cuda-tmp-" + std::to_string(::getpid()));
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);
    if (ec) {
        if (err) *err = "Failed to create temp directory: " + ec.message();
        return false;
    }

    auto tgz = tmp_dir / "ort-gpu.tgz";
    OC_LOG_INFO("cuda", "Downloading ONNX Runtime GPU runtime from " + url);
    std::string dl_err;
    if (!download_https_to_file(url, tgz, 1024ULL * 1024ULL * 1024ULL, &dl_err, progress)) {
        std::filesystem::remove_all(tmp_dir, ec);
        if (err) *err = dl_err;
        return false;
    }

    if (progress) progress(0, 0, "Extracting ONNX Runtime GPU libraries...");
    int rc = 1;
    if (!exec_wait({"tar", "-xzf", tgz.string(), "-C", tmp_dir.string()}, &rc) || rc != 0) {
        std::filesystem::remove_all(tmp_dir, ec);
        if (err) *err = "Failed to extract archive (tar exit " + std::to_string(rc) + ")";
        return false;
    }

    // Locate extracted lib/ dir
    std::filesystem::path extracted_lib;
    for (const auto& entry : std::filesystem::directory_iterator(tmp_dir, ec)) {
        if (entry.is_directory() && std::filesystem::exists(entry.path() / "lib" / "libonnxruntime.so", ec)) {
            extracted_lib = entry.path() / "lib";
            break;
        }
    }
    if (extracted_lib.empty()) {
        std::filesystem::remove_all(tmp_dir, ec);
        if (err) *err = "Extracted archive did not contain lib/libonnxruntime.so";
        return false;
    }

    auto dest_lib = base / "lib";
    std::filesystem::remove_all(dest_lib, ec);
    std::filesystem::create_directories(dest_lib, ec);
    for (const auto& entry : std::filesystem::directory_iterator(extracted_lib, ec)) {
        std::filesystem::copy(entry.path(), dest_lib / entry.path().filename(),
                              std::filesystem::copy_options::copy_symlinks |
                              std::filesystem::copy_options::overwrite_existing, ec);
    }

    std::filesystem::remove_all(tmp_dir, ec);

    // Optional: also stage CUDA 12 / cuDNN 9 redist libs so thin installs work without system CUDA toolkit
    if (!use_cuda13) {
        auto exe = paths::executable_dir();
        const std::vector<std::filesystem::path> stager_candidates = {
            exe / ".." / "share" / "opencast" / "scripts" / "stage_cuda_redist.py",
            std::filesystem::path("/usr/share/opencast/scripts/stage_cuda_redist.py"),
            exe / ".." / "scripts" / "stage_cuda_redist.py",
        };
        std::filesystem::path stager;
        for (const auto& c : stager_candidates) {
            if (std::filesystem::is_regular_file(c, ec)) {
                stager = c;
                break;
            }
        }
        if (!stager.empty()) {
            if (progress) progress(0, 0, "Staging CUDA 12 / cuDNN 9 redist libraries...");
            auto dest_cuda = dest_lib / "cuda";
            int src_rc = 1;
            if (exec_wait({"python3", stager.string(), "--dest", dest_cuda.string()}, &src_rc) && src_rc == 0) {
                OC_LOG_INFO("cuda", "Staged CUDA 12 / cuDNN 9 redist libs to " + dest_cuda.string());
            } else {
                OC_LOG_WARN("cuda", "Optional CUDA redist staging skipped/failed (exit " +
                                    std::to_string(src_rc) + "); using system CUDA libs if present.");
            }
        } else {
            OC_LOG_WARN("cuda", "stage_cuda_redist.py not found; relying on system CUDA 12 / cuDNN 9 libs.");
        }
    }

    OC_LOG_INFO("cuda", "Installed ONNX Runtime GPU runtime to " + dest_lib.string() +
                        " (restart OpenCast to activate)");
    if (progress) progress(1, 1, "Installed — restart OpenCast to activate CUDA");
    return true;
}

} // namespace opencast
