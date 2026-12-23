#include "audio/audio_devices.hpp"
#include "core/gpu_probe.hpp"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace opencast {

namespace {
std::string trim(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

bool is_opencast_name(const std::string& name) {
    return name.find("opencast_") == 0 || name.find("opencast.") == 0;
}

std::vector<AudioDeviceInfo> parse_pactl_list(const std::string& text, bool is_source,
                                              const std::string& def_name,
                                              bool include_monitors,
                                              bool include_opencast) {
    std::vector<AudioDeviceInfo> out;
    std::istringstream iss(text);
    std::string line;
    AudioDeviceInfo cur;
    bool in_item = false;

    auto flush = [&]() {
        if (!in_item || cur.name.empty()) return;
        bool is_monitor = (cur.name.size() > 8 && cur.name.substr(cur.name.size() - 8) == ".monitor");
        cur.is_opencast = is_opencast_name(cur.name);
        cur.is_default = (!def_name.empty() && cur.name == def_name);
        if (cur.description.empty()) cur.description = cur.name;
        if ((!is_source || include_monitors || !is_monitor) &&
            (include_opencast || !cur.is_opencast)) {
            out.push_back(cur);
        }
        cur = AudioDeviceInfo{};
        in_item = false;
    };

    while (std::getline(iss, line)) {
        if (line.rfind("Source #", 0) == 0 || line.rfind("Sink #", 0) == 0) {
            flush();
            in_item = true;
            cur.is_source = is_source;
            continue;
        }
        if (!in_item) continue;
        std::string t = trim(line);
        if (t.rfind("Name:", 0) == 0) {
            cur.name = trim(t.substr(5));
        } else if (t.rfind("Description:", 0) == 0) {
            cur.description = trim(t.substr(12));
        }
    }
    flush();
    return out;
}
} // namespace

std::string default_audio_source() {
    std::string out;
    int rc = 1;
    if (run_exec_capture({"pactl", "get-default-source"}, out, &rc) && rc == 0) {
        return trim(out);
    }
    return {};
}

std::string default_audio_sink() {
    std::string out;
    int rc = 1;
    if (run_exec_capture({"pactl", "get-default-sink"}, out, &rc) && rc == 0) {
        return trim(out);
    }
    return {};
}

std::vector<AudioDeviceInfo> list_audio_sources(bool include_monitors, bool include_opencast) {
    std::string out;
    int rc = 1;
    if (!run_exec_capture({"pactl", "list", "sources"}, out, &rc) || rc != 0) {
        return {};
    }
    return parse_pactl_list(out, true, default_audio_source(), include_monitors, include_opencast);
}

std::vector<AudioDeviceInfo> list_audio_sinks(bool include_opencast) {
    std::string out;
    int rc = 1;
    if (!run_exec_capture({"pactl", "list", "sinks"}, out, &rc) || rc != 0) {
        return {};
    }
    return parse_pactl_list(out, false, default_audio_sink(), false, include_opencast);
}

} // namespace opencast
