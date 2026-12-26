#include "core/ort_loader.hpp"
#include "core/logger.hpp"

#include <algorithm>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <mutex>

namespace opencast {

namespace {
std::mutex g_ort_mutex;
bool g_loaded = false;
void* g_ort_handle = nullptr;
std::string g_loaded_path;
bool g_has_cuda_lib = false;
bool g_has_trt_lib = false;
std::unique_ptr<Ort::Env> g_env;

bool is_forbidden_host_lib(const std::string& name) {
    return name.rfind("libcuda.so", 0) == 0 ||
           name.rfind("libGL.so", 0) == 0 ||
           name.rfind("libGLX.so", 0) == 0 ||
           name.rfind("libEGL.so", 0) == 0 ||
           name.rfind("libX11.so", 0) == 0 ||
           name.rfind("libc.so", 0) == 0;
}

int cuda_preload_priority(const std::string& name) {
    if (name.rfind("libcudart", 0) == 0) return 0;
    if (name.rfind("libnvJitLink", 0) == 0) return 1;
    if (name.rfind("libnvrtc", 0) == 0) return 2;
    if (name.rfind("libcublasLt", 0) == 0) return 3;
    if (name.rfind("libcublas", 0) == 0) return 4;
    if (name.rfind("libcufft", 0) == 0) return 5;
    if (name.rfind("libcurand", 0) == 0) return 6;
    if (name.rfind("libcudnn.so", 0) == 0) return 7;
    if (name.rfind("libcudnn_ops", 0) == 0) return 8;
    if (name.rfind("libcudnn_cnn", 0) == 0) return 9;
    if (name.rfind("libcudnn_adv", 0) == 0) return 10;
    if (name.rfind("libcudnn_graph", 0) == 0) return 11;
    if (name.rfind("libcudnn", 0) == 0) return 12;
    return 20;
}

void preload_dir_libs(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return;
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        std::string name = e.path().filename().string();
        if (name.find(".so") != std::string::npos && !is_forbidden_host_lib(name)) {
            files.push_back(e.path());
        }
    }
    std::sort(files.begin(), files.end(), [](const std::filesystem::path& a, const std::filesystem::path& b) {
        std::string na = a.filename().string();
        std::string nb = b.filename().string();
        int pa = cuda_preload_priority(na);
        int pb = cuda_preload_priority(nb);
        if (pa != pb) return pa < pb;
        return na < nb;
    });
    // Two-pass load so interdependent cuDNN/cuBLAS plugins resolve cleanly.
    std::vector<std::filesystem::path> retry;
    for (const auto& f : files) {
        if (!::dlopen(f.c_str(), RTLD_LAZY | RTLD_GLOBAL)) {
            retry.push_back(f);
        }
    }
    for (const auto& f : retry) {
        ::dlopen(f.c_str(), RTLD_LAZY | RTLD_GLOBAL);
    }
}

std::vector<std::filesystem::path> ort_candidates() {
    std::vector<std::filesystem::path> out;
    if (const char* env = std::getenv("OPENCAST_ORT_LIB"); env && *env) {
        out.emplace_back(env);
    }
    out.push_back(paths::cuda_runtime_dir() / "lib" / "libonnxruntime.so");

    auto exe = paths::executable_dir();
    out.push_back(exe / "libonnxruntime.so");
    out.push_back(exe / "lib" / "libonnxruntime.so");
    out.push_back(exe / ".." / "lib" / "libonnxruntime.so");
    out.push_back(exe / ".." / "lib" / "opencast" / "libonnxruntime.so");
    out.push_back(exe / ".." / "third_party" / "onnxruntime" / "lib-cuda" / "libonnxruntime.so");
    out.push_back(exe / ".." / "third_party" / "onnxruntime" / "lib-cpu" / "libonnxruntime.so");
    out.push_back("/usr/lib/opencast/libonnxruntime.so");
    out.push_back("/usr/local/lib/libonnxruntime.so");
    out.push_back("/usr/lib/x86_64-linux-gnu/libonnxruntime.so");
    return out;
}

std::vector<std::string> get_io_names(Ort::Session& session, bool inputs) {
    Ort::AllocatorWithDefaultOptions alloc;
    size_t n = inputs ? session.GetInputCount() : session.GetOutputCount();
    std::vector<std::string> names;
    names.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        auto s = inputs ? session.GetInputNameAllocated(i, alloc)
                        : session.GetOutputNameAllocated(i, alloc);
        names.emplace_back(s.get());
    }
    return names;
}

} // namespace

OrtLoader& OrtLoader::instance() {
    static OrtLoader loader;
    return loader;
}

bool OrtLoader::ensure_loaded(std::string* err) {
    std::lock_guard<std::mutex> lock(g_ort_mutex);
    if (g_loaded) return true;

    std::error_code ec;
    std::filesystem::path chosen;
    for (const auto& c : ort_candidates()) {
        if (std::filesystem::exists(c, ec)) {
            chosen = std::filesystem::weakly_canonical(c, ec);
            if (ec) chosen = c;
            break;
        }
    }

    if (chosen.empty()) {
        if (err) *err = "Could not locate libonnxruntime.so (set OPENCAST_ORT_LIB or run scripts/fetch_deps.sh)";
        return false;
    }

    auto dir = chosen.parent_path();
    // Preload bundled and downloaded CUDA redist libs in dependency order (never host driver libcuda.so.1)
    preload_dir_libs(dir / "cuda");
    auto downloaded_cuda = paths::cuda_runtime_dir() / "lib" / "cuda";
    if (downloaded_cuda != dir / "cuda") {
        preload_dir_libs(downloaded_cuda);
    }

    auto shared_prov = dir / "libonnxruntime_providers_shared.so";
    if (std::filesystem::exists(shared_prov, ec)) {
        ::dlopen(shared_prov.c_str(), RTLD_NOW | RTLD_GLOBAL);
    }

    g_has_cuda_lib = std::filesystem::exists(dir / "libonnxruntime_providers_cuda.so", ec);
    g_has_trt_lib = std::filesystem::exists(dir / "libonnxruntime_providers_tensorrt.so", ec);

    g_ort_handle = ::dlopen(chosen.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!g_ort_handle) {
        const char* dlerr = ::dlerror();
        if (err) *err = std::string("dlopen failed for ") + chosen.string() + ": " + (dlerr ? dlerr : "unknown");
        return false;
    }

    using OrtGetApiBase_t = const OrtApiBase* (*)();
    auto get_base = reinterpret_cast<OrtGetApiBase_t>(::dlsym(g_ort_handle, "OrtGetApiBase"));
    if (!get_base) {
        if (err) *err = "Missing symbol OrtGetApiBase in " + chosen.string();
        return false;
    }

    const OrtApiBase* base = get_base();
    if (!base) {
        if (err) *err = "OrtGetApiBase() returned null";
        return false;
    }

    const OrtApi* api = base->GetApi(ORT_API_VERSION);
    if (!api) {
        // Try slightly older ABI if a user installed an older runtime
        api = base->GetApi(17);
    }
    if (!api) {
        if (err) *err = "Incompatible ONNX Runtime API version";
        return false;
    }

    Ort::InitApi(api);
    g_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_ERROR, "opencast");
    g_loaded_path = chosen.string();
    g_loaded = true;

    OC_LOG_INFO("ort", "Loaded ONNX Runtime from " + g_loaded_path +
                       " (cuda_ep=" + (g_has_cuda_lib ? "yes" : "no") +
                       ", trt_ep=" + (g_has_trt_lib ? "yes" : "no") + ")");
    return true;
}

bool OrtLoader::is_loaded() const {
    std::lock_guard<std::mutex> lock(g_ort_mutex);
    return g_loaded;
}

std::string OrtLoader::loaded_path() const {
    std::lock_guard<std::mutex> lock(g_ort_mutex);
    return g_loaded_path;
}

bool OrtLoader::has_cuda_provider() const {
    std::lock_guard<std::mutex> lock(g_ort_mutex);
    return g_has_cuda_lib;
}

bool OrtLoader::has_tensorrt_provider() const {
    std::lock_guard<std::mutex> lock(g_ort_mutex);
    return g_has_trt_lib;
}

Ort::Env& OrtLoader::env() {
    return *g_env;
}

bool OrtLoader::create_session(const std::string& model_path,
                               ProviderPref pref,
                               int gpu_index,
                               int intra_threads,
                               bool allow_spinning,
                               OrtSessionHandle& out,
                               std::string* err) {
    if (!ensure_loaded(err)) return false;

    auto build_opts = [&]() {
        Ort::SessionOptions opts;
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        opts.SetLogSeverityLevel(3);
        if (intra_threads > 0) {
            opts.SetIntraOpNumThreads(intra_threads);
            opts.SetInterOpNumThreads(1);
        }
        try {
            opts.AddConfigEntry("session.intra_op.allow_spinning", allow_spinning ? "1" : "0");
            opts.AddConfigEntry("session.inter_op.allow_spinning", allow_spinning ? "1" : "0");
        } catch (...) {
        }
        return opts;
    };

    std::vector<std::string> attempts;
    if (pref == ProviderPref::Cpu) {
        attempts = {"CPU"};
    } else if (pref == ProviderPref::TensorRt) {
        attempts = {"TensorRT", "CUDA", "CPU"};
    } else if (pref == ProviderPref::Cuda) {
        attempts = {"CUDA", "CPU"};
    } else {
        // Auto: prefer CUDA then CPU (TensorRT has long first-run engine compile)
        attempts = {"CUDA", "CPU"};
    }

    std::string last_err;
    for (const auto& ep : attempts) {
        if (ep == "TensorRT" && !g_has_trt_lib) continue;
        if (ep == "CUDA" && !g_has_cuda_lib) continue;
        try {
            Ort::SessionOptions opts = build_opts();
            if (ep == "TensorRT") {
                OrtTensorRTProviderOptions trt{};
                trt.device_id = gpu_index;
                trt.trt_fp16_enable = 1;
                trt.trt_engine_cache_enable = 1;
                auto cache = (paths::cache_dir() / "trt_cache").string();
                std::error_code ec;
                std::filesystem::create_directories(cache, ec);
                trt.trt_engine_cache_path = cache.c_str();
                opts.AppendExecutionProvider_TensorRT(trt);
            } else if (ep == "CUDA") {
                OrtCUDAProviderOptions cuda{};
                cuda.device_id = gpu_index;
                cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
                opts.AppendExecutionProvider_CUDA(cuda);
            }
            auto session = std::make_unique<Ort::Session>(env(), model_path.c_str(), opts);
            out.input_names = get_io_names(*session, true);
            out.output_names = get_io_names(*session, false);
            out.session = std::move(session);
            out.active_provider = ep;
            OC_LOG_INFO("ort", "Created session for " + std::filesystem::path(model_path).filename().string() +
                               " on " + ep);
            return true;
        } catch (const std::exception& ex) {
            last_err = ex.what();
            OC_LOG_WARN("ort", ep + " session init failed for " + model_path + ": " + last_err);
        }
    }

    if (err) *err = last_err.empty() ? "No execution provider succeeded" : last_err;
    return false;
}

} // namespace opencast
