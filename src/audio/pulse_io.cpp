#include "audio/pulse_io.hpp"

#include <dlfcn.h>
#include <mutex>

namespace opencast {

namespace {
// ABI-compatible structs matching <pulse/sample.h> and <pulse/def.h>
constexpr int PA_SAMPLE_FLOAT32LE = 5;
constexpr int PA_STREAM_PLAYBACK = 1;
constexpr int PA_STREAM_RECORD = 2;

struct pa_sample_spec_compat {
    int format;
    uint32_t rate;
    uint8_t channels;
};

struct pa_buffer_attr_compat {
    uint32_t maxlength;
    uint32_t tlength;
    uint32_t prebuf;
    uint32_t minreq;
    uint32_t fragsize;
};

struct PulseApi {
    void* lib = nullptr;
    void* (*simple_new)(const char*, const char*, int, const char*, const char*,
                        const pa_sample_spec_compat*, const void*, const pa_buffer_attr_compat*, int*) = nullptr;
    void (*simple_free)(void*) = nullptr;
    int (*simple_read)(void*, void*, size_t, int*) = nullptr;
    int (*simple_write)(void*, const void*, size_t, int*) = nullptr;
    int (*simple_flush)(void*, int*) = nullptr;
    const char* (*strerror_fn)(int) = nullptr;
};

std::mutex g_mutex;
PulseApi g_api;
bool g_tried = false;

bool load_pulse_api() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_tried) return g_api.lib != nullptr;
    g_tried = true;
    void* lib = ::dlopen("libpulse-simple.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = ::dlopen("libpulse-simple.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;

    g_api.simple_new = reinterpret_cast<decltype(g_api.simple_new)>(::dlsym(lib, "pa_simple_new"));
    g_api.simple_free = reinterpret_cast<decltype(g_api.simple_free)>(::dlsym(lib, "pa_simple_free"));
    g_api.simple_read = reinterpret_cast<decltype(g_api.simple_read)>(::dlsym(lib, "pa_simple_read"));
    g_api.simple_write = reinterpret_cast<decltype(g_api.simple_write)>(::dlsym(lib, "pa_simple_write"));
    g_api.simple_flush = reinterpret_cast<decltype(g_api.simple_flush)>(::dlsym(lib, "pa_simple_flush"));
    g_api.strerror_fn = reinterpret_cast<decltype(g_api.strerror_fn)>(::dlsym(lib, "pa_strerror"));

    if (!g_api.simple_new || !g_api.simple_free || !g_api.simple_read || !g_api.simple_write) {
        ::dlclose(lib);
        return false;
    }
    g_api.lib = lib;
    return true;
}

std::string pa_err_str(int code) {
    if (g_api.strerror_fn) {
        const char* s = g_api.strerror_fn(code);
        if (s) return s;
    }
    return "PulseAudio error " + std::to_string(code);
}
} // namespace

PulseSimpleStream::~PulseSimpleStream() {
    close();
}

bool PulseSimpleStream::is_library_available() {
    return load_pulse_api();
}

bool PulseSimpleStream::open(PulseDir dir,
                             const std::string& device_name,
                             const std::string& stream_name,
                             uint32_t sample_rate,
                             uint8_t channels,
                             std::string* err) {
    close();
    if (!load_pulse_api()) {
        if (err) *err = "libpulse-simple.so.0 not found";
        return false;
    }

    pa_sample_spec_compat ss{};
    ss.format = PA_SAMPLE_FLOAT32LE;
    ss.rate = sample_rate;
    ss.channels = channels;

    // Low-latency ~20ms buffer (960 samples @ 48kHz mono float32)
    uint32_t hop_bytes = (sample_rate / 100) * channels * sizeof(float);
    pa_buffer_attr_compat attr{};
    attr.maxlength = hop_bytes * 8;
    attr.tlength = hop_bytes * 2;
    attr.prebuf = hop_bytes;
    attr.minreq = hop_bytes;
    attr.fragsize = hop_bytes;

    int pa_dir = (dir == PulseDir::Record) ? PA_STREAM_RECORD : PA_STREAM_PLAYBACK;
    int error = 0;
    const char* dev = device_name.empty() ? nullptr : device_name.c_str();
    handle_ = g_api.simple_new(nullptr, "OpenCast", pa_dir, dev, stream_name.c_str(), &ss, nullptr, &attr, &error);
    if (!handle_) {
        if (err) *err = pa_err_str(error);
        return false;
    }
    return true;
}

bool PulseSimpleStream::read_f32(float* dst, size_t samples, std::string* err) {
    if (!handle_ || !dst || samples == 0) return false;
    int error = 0;
    if (g_api.simple_read(handle_, dst, samples * sizeof(float), &error) < 0) {
        if (err) *err = pa_err_str(error);
        return false;
    }
    return true;
}

bool PulseSimpleStream::write_f32(const float* src, size_t samples, std::string* err) {
    if (!handle_ || !src || samples == 0) return false;
    int error = 0;
    if (g_api.simple_write(handle_, src, samples * sizeof(float), &error) < 0) {
        if (err) *err = pa_err_str(error);
        return false;
    }
    return true;
}

void PulseSimpleStream::flush() {
    if (handle_ && g_api.simple_flush) {
        int error = 0;
        g_api.simple_flush(handle_, &error);
    }
}

void PulseSimpleStream::close() {
    if (handle_ && g_api.simple_free) {
        g_api.simple_free(handle_);
        handle_ = nullptr;
    }
}

} // namespace opencast
