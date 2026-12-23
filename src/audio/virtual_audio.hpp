#pragma once

#include <string>

namespace opencast {

inline constexpr const char* kVirtualMicSinkName = "opencast_mic_sink";
inline constexpr const char* kVirtualMicSourceName = "opencast_mic";
inline constexpr const char* kVirtualSpkSinkName = "opencast_spk_sink";

struct VirtualAudioStatus {
    std::string backend; // "pulse", "pw-loopback", ""
    bool mic_active = false;
    bool speaker_active = false;
    std::string mic_sink_name = kVirtualMicSinkName;
    std::string mic_source_name = kVirtualMicSourceName;
    std::string spk_sink_name = kVirtualSpkSinkName;
    std::string detail;
};

class VirtualAudioManager {
public:
    VirtualAudioManager() = default;
    ~VirtualAudioManager();

    VirtualAudioManager(const VirtualAudioManager&) = delete;
    VirtualAudioManager& operator=(const VirtualAudioManager&) = delete;

    static std::string detect_backend();
    static bool flatpak_pulse_socket_stale();

    bool ensure_virtual_mic(std::string* err = nullptr);
    void destroy_virtual_mic();

    bool ensure_virtual_speakers(std::string* err = nullptr);
    void destroy_virtual_speakers();

    void destroy_all();
    VirtualAudioStatus status() const;

private:
    int mic_sink_module_id_ = -1;
    int mic_source_module_id_ = -1;
    int spk_sink_module_id_ = -1;
    pid_t pw_mic_pid_ = -1;
    pid_t pw_spk_pid_ = -1;
    bool mic_active_ = false;
    bool spk_active_ = false;
    std::string last_detail_;
};

} // namespace opencast
