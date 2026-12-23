#include "core/gpu_probe.hpp"
#include "core/config.hpp"

#include <linux/videodev2.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <sys/ioctl.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <unistd.h>

namespace opencast {

using json = nlohmann::json;

namespace {

std::string trim(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string read_os_pretty() {
    std::ifstream ifs("/etc/os-release");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("PRETTY_NAME=", 0) == 0) {
            std::string v = line.substr(12);
            if (v.size() >= 2 && v.front() == '"' && v.back() == '"') {
                v = v.substr(1, v.size() - 2);
            }
            return v;
        }
    }
    return "Linux";
}

void probe_libcuda(SystemProbe& p) {
    void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        return;
    }
    p.libcuda_present = true;

    using cuInit_t = int (*)(unsigned int);
    using cuDriverGetVersion_t = int (*)(int*);
    using cuDeviceGetCount_t = int (*)(int*);
    using cuDeviceGet_t = int (*)(int*, int);
    using cuDeviceGetName_t = int (*)(char*, int, int);
    using cuDeviceTotalMem_v2_t = int (*)(size_t*, int);

    auto fn_init = reinterpret_cast<cuInit_t>(::dlsym(lib, "cuInit"));
    auto fn_drv = reinterpret_cast<cuDriverGetVersion_t>(::dlsym(lib, "cuDriverGetVersion"));
    auto fn_cnt = reinterpret_cast<cuDeviceGetCount_t>(::dlsym(lib, "cuDeviceGetCount"));
    auto fn_get = reinterpret_cast<cuDeviceGet_t>(::dlsym(lib, "cuDeviceGet"));
    auto fn_name = reinterpret_cast<cuDeviceGetName_t>(::dlsym(lib, "cuDeviceGetName"));
    auto fn_mem = reinterpret_cast<cuDeviceTotalMem_v2_t>(::dlsym(lib, "cuDeviceTotalMem_v2"));

    if (fn_drv) {
        int ver = 0;
        if (fn_drv(&ver) == 0) {
            p.cuda_driver_version = ver;
        }
    }
    if (fn_init && fn_cnt && fn_get && fn_name && fn_init(0) == 0) {
        int count = 0;
        if (fn_cnt(&count) == 0 && count > 0) {
            for (int i = 0; i < count; ++i) {
                int dev = 0;
                if (fn_get(&dev, i) != 0) continue;
                char name[256] = {};
                if (fn_name(name, sizeof(name), dev) != 0) {
                    std::snprintf(name, sizeof(name), "NVIDIA GPU %d", i);
                }
                size_t mem = 0;
                if (fn_mem) fn_mem(&mem, dev);
                p.gpus.push_back(GpuDeviceInfo{i, name, static_cast<uint64_t>(mem), "libcuda"});
            }
        }
    }
    ::dlclose(lib);
}

void probe_nvidia_smi_fallback(SystemProbe& p) {
    if (!p.gpus.empty() || !command_exists("nvidia-smi")) return;
    std::string out;
    int rc = 1;
    if (!run_exec_capture({"nvidia-smi", "--query-gpu=index,name,memory.total",
                           "--format=csv,noheader,nounits"}, out, &rc) || rc != 0) {
        return;
    }
    std::istringstream iss(out);
    std::string line;
    while (std::getline(iss, line)) {
        std::istringstream ls(line);
        std::string idx_s, name_s, mem_s;
        if (!std::getline(ls, idx_s, ',')) continue;
        if (!std::getline(ls, name_s, ',')) continue;
        if (!std::getline(ls, mem_s, ',')) mem_s = "0";
        GpuDeviceInfo g;
        g.index = std::atoi(trim(idx_s).c_str());
        g.name = trim(name_s);
        g.total_mem_bytes = static_cast<uint64_t>(std::strtoull(trim(mem_s).c_str(), nullptr, 10)) * 1024ULL * 1024ULL;
        g.source = "nvidia-smi";
        p.gpus.push_back(g);
    }
}

void probe_v4l2(SystemProbe& p) {
    // Check /sys/module/v4l2loopback
    std::error_code ec;
    p.v4l2loopback_loaded = std::filesystem::exists("/sys/module/v4l2loopback", ec);

    if (!std::filesystem::exists("/dev", ec)) return;
    std::vector<std::string> devs;
    for (const auto& entry : std::filesystem::directory_iterator("/dev", ec)) {
        std::string name = entry.path().filename().string();
        if (name.rfind("video", 0) == 0) {
            devs.push_back(entry.path().string());
        }
    }
    std::sort(devs.begin(), devs.end());
    for (const auto& dev : devs) {
        int fd = ::open(dev.c_str(), O_RDWR | O_NONBLOCK);
        if (fd < 0) fd = ::open(dev.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd < 0) continue;
        v4l2_capability cap{};
        if (::ioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
            std::string card(reinterpret_cast<const char*>(cap.card));
            std::string drv(reinterpret_cast<const char*>(cap.driver));
            std::string low_card = to_lower(card);
            std::string low_drv = to_lower(drv);
            bool is_loop = (low_drv.find("v4l2loopback") != std::string::npos) ||
                           (low_card.find("opencast") != std::string::npos) ||
                           (low_card.find("nvbroadcast") != std::string::npos) ||
                           (low_card.find("v4l2loopback") != std::string::npos) ||
                           (low_card.find("obs virtual") != std::string::npos);
            uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
            if (is_loop) {
                p.v4l2loopback_loaded = true;
                p.loopback_devices.push_back(dev + " (" + card + ")");
            } else if (caps & V4L2_CAP_VIDEO_CAPTURE) {
                p.physical_cameras.push_back(dev + " (" + card + ")");
            }
        }
        ::close(fd);
    }
}

void probe_ort(SystemProbe& p) {
    std::vector<std::filesystem::path> candidates;
    const char* env_ort = std::getenv("OPENCAST_ORT_LIB");
    if (env_ort && *env_ort) candidates.emplace_back(env_ort);

    auto cuda_dir = paths::cuda_runtime_dir();
    p.cuda_runtime_path = cuda_dir.string();
    std::error_code ec;
    if (std::filesystem::exists(cuda_dir / "lib" / "libonnxruntime.so", ec)) {
        p.cuda_runtime_downloaded = true;
        candidates.push_back(cuda_dir / "lib" / "libonnxruntime.so");
    }

    auto exe = paths::executable_dir();
    candidates.push_back(exe / "lib" / "libonnxruntime.so");
    candidates.push_back(exe / ".." / "lib" / "libonnxruntime.so");
    candidates.push_back(exe / ".." / "lib" / "opencast" / "libonnxruntime.so");
    candidates.push_back(exe / ".." / "third_party" / "onnxruntime" / "lib-cuda" / "libonnxruntime.so");
    candidates.push_back(exe / ".." / "third_party" / "onnxruntime" / "lib-cpu" / "libonnxruntime.so");
    candidates.push_back("/usr/lib/opencast/libonnxruntime.so");
    candidates.push_back("/usr/local/lib/libonnxruntime.so");
    candidates.push_back("/usr/lib/x86_64-linux-gnu/libonnxruntime.so");

    for (const auto& c : candidates) {
        if (std::filesystem::exists(c, ec)) {
            p.ort_lib_found = true;
            auto canon = std::filesystem::weakly_canonical(c, ec);
            p.ort_lib_path = ec ? c.string() : canon.string();
            auto dir = std::filesystem::path(p.ort_lib_path).parent_path();
            if (std::filesystem::exists(dir / "libonnxruntime_providers_cuda.so", ec)) {
                p.ort_cuda_provider_lib_found = true;
            }
            break;
        }
    }
}

} // namespace

bool command_exists(const std::string& cmd) {
    if (cmd.empty()) return false;
    if (cmd.find('/') != std::string::npos) {
        return ::access(cmd.c_str(), X_OK) == 0;
    }
    const char* path_env = std::getenv("PATH");
    if (!path_env) return false;
    std::istringstream iss(path_env);
    std::string dir;
    while (std::getline(iss, dir, ':')) {
        if (dir.empty()) continue;
        std::string full = dir + "/" + cmd;
        if (::access(full.c_str(), X_OK) == 0) return true;
    }
    return false;
}

bool run_exec_capture(const std::vector<std::string>& args, std::string& stdout_out, int* exit_code) {
    stdout_out.clear();
    if (args.empty()) return false;

    int pipefd[2];
    if (::pipe(pipefd) != 0) return false;

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return false;
    }
    if (pid == 0) {
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) {
            ::dup2(devnull, STDERR_FILENO);
            ::close(devnull);
        }
        ::close(pipefd[1]);

        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& a : args) {
            argv.push_back(const_cast<char*>(a.c_str()));
        }
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }

    ::close(pipefd[1]);
    char buf[4096];
    for (;;) {
        ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
        if (n > 0) {
            stdout_out.append(buf, static_cast<size_t>(n));
        } else if (n == 0) {
            break;
        } else if (errno != EINTR) {
            break;
        }
    }
    ::close(pipefd[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (exit_code) *exit_code = code;
    return true;
}

std::string detect_package_env() {
    if (const char* v = std::getenv("APPIMAGE"); v && *v) return "appimage";
    if (const char* v = std::getenv("FLATPAK_ID"); v && *v) return "flatpak";
    if (const char* v = std::getenv("SNAP"); v && *v) return "snap";
    return "native";
}

SystemProbe probe_system() {
    SystemProbe p;
    p.os_pretty = read_os_pretty();
    struct utsname u{};
    if (::uname(&u) == 0) p.arch = u.machine;
    p.package_env = detect_package_env();
    p.build_variant = OPENCAST_VARIANT;

    probe_libcuda(p);
    probe_nvidia_smi_fallback(p);

    p.pactl_present = command_exists("pactl");
    p.pw_loopback_present = command_exists("pw-loopback");
    if (p.pactl_present) {
        std::string out;
        int rc = 1;
        if (run_exec_capture({"pactl", "info"}, out, &rc) && rc == 0) {
            p.pipewire_running = true;
        }
    }

    probe_v4l2(p);
    probe_ort(p);

    const char* disp = std::getenv("DISPLAY");
    p.x11_display_set = (disp && *disp);
    return p;
}

std::string format_system_probe_text(const SystemProbe& p) {
    std::ostringstream oss;
    oss << "OpenCast " << OPENCAST_VERSION << " (" << p.build_variant << " build, " << p.package_env << ")\n";
    oss << "OS: " << p.os_pretty << " (" << p.arch << ")\n";
    oss << "Display (X11): " << (p.x11_display_set ? "available" : "headless / unset") << "\n";
    oss << "CUDA driver (libcuda.so.1): " << (p.libcuda_present ? "found" : "not found");
    if (p.cuda_driver_version > 0) {
        oss << " (CUDA " << (p.cuda_driver_version / 1000) << "." << ((p.cuda_driver_version % 1000) / 10) << ")";
    }
    oss << "\n";
    if (p.gpus.empty()) {
        oss << "NVIDIA GPUs: none detected (CPU mode active)\n";
    } else {
        for (const auto& g : p.gpus) {
            oss << "GPU[" << g.index << "]: " << g.name
                << " (" << (g.total_mem_bytes / (1024ULL * 1024ULL)) << " MiB, via " << g.source << ")\n";
        }
    }
    oss << "ONNX Runtime: " << (p.ort_lib_found ? p.ort_lib_path : "NOT FOUND")
        << " | CUDA EP lib: " << (p.ort_cuda_provider_lib_found ? "present" : "absent") << "\n";
    oss << "Audio tools: pactl=" << (p.pactl_present ? "yes" : "no")
        << " pw-loopback=" << (p.pw_loopback_present ? "yes" : "no")
        << " server=" << (p.pipewire_running ? "running" : "unreachable") << "\n";
    oss << "v4l2loopback: " << (p.v4l2loopback_loaded ? "loaded" : "not loaded")
        << " | loopback devices: " << p.loopback_devices.size()
        << " | physical cameras: " << p.physical_cameras.size() << "\n";
    for (const auto& d : p.loopback_devices) oss << "  loopback: " << d << "\n";
    for (const auto& d : p.physical_cameras) oss << "  camera:   " << d << "\n";
    return oss.str();
}

std::string format_system_probe_json(const SystemProbe& p) {
    json j;
    j["version"] = OPENCAST_VERSION;
    j["build_variant"] = p.build_variant;
    j["package_env"] = p.package_env;
    j["os"] = p.os_pretty;
    j["arch"] = p.arch;
    j["x11_display_set"] = p.x11_display_set;
    j["libcuda_present"] = p.libcuda_present;
    j["cuda_driver_version"] = p.cuda_driver_version;
    j["gpus"] = json::array();
    for (const auto& g : p.gpus) {
        j["gpus"].push_back({
            {"index", g.index},
            {"name", g.name},
            {"total_mem_bytes", g.total_mem_bytes},
            {"source", g.source},
        });
    }
    j["ort_lib_found"] = p.ort_lib_found;
    j["ort_lib_path"] = p.ort_lib_path;
    j["ort_cuda_provider_lib_found"] = p.ort_cuda_provider_lib_found;
    j["cuda_runtime_downloaded"] = p.cuda_runtime_downloaded;
    j["cuda_runtime_path"] = p.cuda_runtime_path;
    j["pactl_present"] = p.pactl_present;
    j["pw_loopback_present"] = p.pw_loopback_present;
    j["pipewire_running"] = p.pipewire_running;
    j["v4l2loopback_loaded"] = p.v4l2loopback_loaded;
    j["loopback_devices"] = p.loopback_devices;
    j["physical_cameras"] = p.physical_cameras;
    return j.dump(2);
}

} // namespace opencast
