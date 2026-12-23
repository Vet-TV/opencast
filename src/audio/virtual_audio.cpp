#include "audio/virtual_audio.hpp"
#include "core/gpu_probe.hpp"
#include "core/logger.hpp"

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <signal.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace opencast {

namespace {
constexpr const char* kFlatpakPulseSocket = "/run/flatpak/pulse/native";

std::string trim(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

int parse_module_id(const std::string& out) {
    std::string t = trim(out);
    if (t.empty()) return -1;
    char* end = nullptr;
    long val = std::strtol(t.c_str(), &end, 10);
    if (end == t.c_str() || val < 0) return -1;
    return static_cast<int>(val);
}

void unload_pulse_module(int& id) {
    if (id < 0) return;
    std::string out;
    int rc = 1;
    run_exec_capture({"pactl", "unload-module", std::to_string(id)}, out, &rc);
    id = -1;
}

void stop_pid(pid_t& pid) {
    if (pid <= 0) return;
    ::kill(pid, SIGTERM);
    int status = 0;
    for (int i = 0; i < 10; ++i) {
        pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid || w < 0) {
            pid = -1;
            return;
        }
        ::usleep(50000);
    }
    ::kill(pid, SIGKILL);
    ::waitpid(pid, &status, 0);
    pid = -1;
}

void find_existing_modules(int& mic_sink_id, int& mic_src_id, int& spk_sink_id) {
    mic_sink_id = mic_src_id = spk_sink_id = -1;
    std::string out;
    int rc = 1;
    if (!run_exec_capture({"pactl", "list", "short", "modules"}, out, &rc) || rc != 0) return;
    std::istringstream iss(out);
    std::string line;
    while (std::getline(iss, line)) {
        std::istringstream ls(line);
        std::string id_s, mod_name, args;
        if (!std::getline(ls, id_s, '\t')) continue;
        if (!std::getline(ls, mod_name, '\t')) continue;
        std::getline(ls, args);
        int id = parse_module_id(id_s);
        if (id < 0) continue;
        if (mod_name == "module-null-sink" && args.find(std::string("sink_name=") + kVirtualMicSinkName) != std::string::npos) {
            mic_sink_id = id;
        } else if (mod_name == "module-remap-source" && args.find(std::string("source_name=") + kVirtualMicSourceName) != std::string::npos) {
            mic_src_id = id;
        } else if (mod_name == "module-null-sink" && args.find(std::string("sink_name=") + kVirtualSpkSinkName) != std::string::npos) {
            spk_sink_id = id;
        }
    }
}

pid_t spawn_pw_loopback(const std::vector<std::string>& args) {
    pid_t pid = ::fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        argv.push_back(nullptr);
        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }
    return pid;
}

} // namespace

VirtualAudioManager::~VirtualAudioManager() {
    destroy_all();
}

std::string VirtualAudioManager::detect_backend() {
    if (command_exists("pactl")) return "pulse";
    if (command_exists("pw-loopback")) return "pw-loopback";
    return {};
}

bool VirtualAudioManager::flatpak_pulse_socket_stale() {
    const char* fp = std::getenv("FLATPAK_ID");
    const char* ps = std::getenv("PULSE_SERVER");
    if (!fp || !ps || std::string(ps) != std::string("unix:") + kFlatpakPulseSocket) {
        return false;
    }
    struct stat st{};
    if (::stat(kFlatpakPulseSocket, &st) != 0) return false;
    if (!S_ISSOCK(st.st_mode) || st.st_nlink != 0) return false;
    int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0);
    if (fd < 0) return false;
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", kFlatpakPulseSocket);
    int r = ::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
    int e = errno;
    ::close(fd);
    return r != 0 && e == ECONNREFUSED;
}

bool VirtualAudioManager::ensure_virtual_mic(std::string* err) {
    if (mic_active_) return true;
    std::string backend = detect_backend();
    if (backend == "pulse") {
        if (flatpak_pulse_socket_stale()) {
            if (err) *err = "Flatpak Pulse socket is stale; restart OpenCast";
            last_detail_ = "Stale Flatpak Pulse socket";
            return false;
        }
        int ex_ms = -1, ex_msrc = -1, ex_ss = -1;
        find_existing_modules(ex_ms, ex_msrc, ex_ss);
        if (ex_ms >= 0 && ex_msrc >= 0) {
            mic_sink_module_id_ = ex_ms;
            mic_source_module_id_ = ex_msrc;
            mic_active_ = true;
            last_detail_ = "Adopted existing OpenCast virtual microphone pair";
            OC_LOG_INFO("audio", last_detail_);
            return true;
        }
        if (ex_ms >= 0) unload_pulse_module(ex_ms);
        if (ex_msrc >= 0) unload_pulse_module(ex_msrc);

        std::string out;
        int rc = 1;
        if (!run_exec_capture({
                "pactl", "load-module", "module-null-sink",
                std::string("sink_name=") + kVirtualMicSinkName,
                "sink_properties=device.description=OpenCast_Virtual_Mic_Input",
                "rate=48000", "channels=1", "format=float32le"
            }, out, &rc) || rc != 0) {
            if (err) *err = "Failed to load module-null-sink for virtual mic";
            return false;
        }
        mic_sink_module_id_ = parse_module_id(out);

        if (!run_exec_capture({
                "pactl", "load-module", "module-remap-source",
                std::string("source_name=") + kVirtualMicSourceName,
                std::string("master=") + kVirtualMicSinkName + ".monitor",
                "source_properties=device.description=OpenCast_Virtual_Microphone",
                "rate=48000", "channels=1", "format=float32le"
            }, out, &rc) || rc != 0) {
            unload_pulse_module(mic_sink_module_id_);
            if (err) *err = "Failed to load module-remap-source for virtual mic";
            return false;
        }
        mic_source_module_id_ = parse_module_id(out);
        mic_active_ = true;
        last_detail_ = "Active via PipeWire/Pulse (OpenCast Virtual Microphone)";
        OC_LOG_INFO("audio", last_detail_);
        return true;
    } else if (backend == "pw-loopback") {
        pw_mic_pid_ = spawn_pw_loopback({
            "pw-loopback",
            "--capture-props=node.name=opencast_mic_sink media.class=Audio/Sink node.description=\"OpenCast Mic Input\"",
            "--playback-props=node.name=opencast_mic media.class=Audio/Source node.description=\"OpenCast Virtual Microphone\""
        });
        if (pw_mic_pid_ > 0) {
            mic_active_ = true;
            last_detail_ = "Active via pw-loopback";
            return true;
        }
    }
    if (err) *err = "No virtual audio backend found (install pipewire-bin or pulseaudio-utils)";
    last_detail_ = "No backend available";
    return false;
}

void VirtualAudioManager::destroy_virtual_mic() {
    unload_pulse_module(mic_source_module_id_);
    unload_pulse_module(mic_sink_module_id_);
    stop_pid(pw_mic_pid_);
    mic_active_ = false;
}

bool VirtualAudioManager::ensure_virtual_speakers(std::string* err) {
    if (spk_active_) return true;
    std::string backend = detect_backend();
    if (backend == "pulse") {
        int ex_ms = -1, ex_msrc = -1, ex_ss = -1;
        find_existing_modules(ex_ms, ex_msrc, ex_ss);
        if (ex_ss >= 0) {
            spk_sink_module_id_ = ex_ss;
            spk_active_ = true;
            return true;
        }
        std::string out;
        int rc = 1;
        if (!run_exec_capture({
                "pactl", "load-module", "module-null-sink",
                std::string("sink_name=") + kVirtualSpkSinkName,
                "sink_properties=device.description=OpenCast_Virtual_Speakers",
                "rate=48000", "channels=1", "format=float32le"
            }, out, &rc) || rc != 0) {
            if (err) *err = "Failed to load module-null-sink for virtual speakers";
            return false;
        }
        spk_sink_module_id_ = parse_module_id(out);
        spk_active_ = true;
        OC_LOG_INFO("audio", "Created OpenCast Virtual Speakers sink");
        return true;
    }
    if (err) *err = "pactl not available for virtual speakers";
    return false;
}

void VirtualAudioManager::destroy_virtual_speakers() {
    unload_pulse_module(spk_sink_module_id_);
    stop_pid(pw_spk_pid_);
    spk_active_ = false;
}

void VirtualAudioManager::destroy_all() {
    destroy_virtual_mic();
    destroy_virtual_speakers();
}

VirtualAudioStatus VirtualAudioManager::status() const {
    VirtualAudioStatus st;
    st.backend = detect_backend();
    st.mic_active = mic_active_;
    st.speaker_active = spk_active_;
    st.detail = last_detail_;
    return st;
}

} // namespace opencast
