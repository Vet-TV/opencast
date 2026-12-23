#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace opencast {

enum class PulseDir {
    Record,
    Playback,
};

// Minimal dlopen wrapper around libpulse-simple.so.0 (no libpulse-dev needed).
class PulseSimpleStream {
public:
    PulseSimpleStream() = default;
    ~PulseSimpleStream();

    PulseSimpleStream(const PulseSimpleStream&) = delete;
    PulseSimpleStream& operator=(const PulseSimpleStream&) = delete;

    static bool is_library_available();

    bool open(PulseDir dir,
              const std::string& device_name,
              const std::string& stream_name,
              uint32_t sample_rate = 48000,
              uint8_t channels = 1,
              std::string* err = nullptr);

    bool read_f32(float* dst, size_t samples, std::string* err = nullptr);
    bool write_f32(const float* src, size_t samples, std::string* err = nullptr);
    void flush();
    void close();
    bool is_open() const { return handle_ != nullptr; }

private:
    void* handle_ = nullptr;
};

} // namespace opencast
