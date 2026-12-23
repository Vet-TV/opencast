#pragma once

#include <string>
#include <vector>

namespace opencast {

struct AudioDeviceInfo {
    std::string name;        // Pulse/PipeWire node name
    std::string description; // Human-readable label
    bool is_source = true;
    bool is_default = false;
    bool is_opencast = false;
};

std::vector<AudioDeviceInfo> list_audio_sources(bool include_monitors = false, bool include_opencast = false);
std::vector<AudioDeviceInfo> list_audio_sinks(bool include_opencast = false);
std::string default_audio_source();
std::string default_audio_sink();

} // namespace opencast
