#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace opencast {

struct VideoDeviceInfo {
    std::string path;   // e.g. /dev/video0
    std::string card;   // Human card label
    std::string driver; // e.g. uvcvideo, v4l2loopback
    bool is_virtual = false;
    bool supports_capture = false;
    bool supports_output = false;
};

struct RawFrame {
    int width = 0;
    int height = 0;
    uint32_t pixfmt = 0;
    std::vector<uint8_t> data;
};

std::vector<VideoDeviceInfo> list_video_devices();
std::vector<VideoDeviceInfo> list_physical_cameras();
std::vector<VideoDeviceInfo> list_loopback_outputs();

class V4L2Capture {
public:
    V4L2Capture() = default;
    ~V4L2Capture();

    V4L2Capture(const V4L2Capture&) = delete;
    V4L2Capture& operator=(const V4L2Capture&) = delete;

    // Supports MJPEG / YUYV / RGB24, retries on EBUSY with backoff.
    bool open(const std::string& device, int width, int height, int fps, std::string* err = nullptr);
    bool grab_rgb(std::vector<uint8_t>& rgb_out, int& out_w, int& out_h, std::string* err = nullptr);
    void close();
    bool is_open() const { return fd_ >= 0; }
    int width() const { return width_; }
    int height() const { return height_; }
    uint32_t pixfmt() const { return pixfmt_; }

private:
    struct MmapBuf {
        void* start = nullptr;
        size_t length = 0;
    };
    int fd_ = -1;
    int width_ = 0;
    int height_ = 0;
    uint32_t pixfmt_ = 0;
    std::vector<MmapBuf> buffers_;
};

class V4L2VirtualOut {
public:
    V4L2VirtualOut() = default;
    ~V4L2VirtualOut();

    V4L2VirtualOut(const V4L2VirtualOut&) = delete;
    V4L2VirtualOut& operator=(const V4L2VirtualOut&) = delete;

    bool open(const std::string& device, int width, int height, std::string* err = nullptr);
    bool write_rgb(const uint8_t* rgb, int width, int height, std::string* err = nullptr);
    void close();
    bool is_open() const { return fd_ >= 0; }

private:
    int fd_ = -1;
    int width_ = 0;
    int height_ = 0;
    std::vector<uint8_t> yuyv_buf_;
};

} // namespace opencast
