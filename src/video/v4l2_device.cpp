#include "video/v4l2_device.hpp"
#include "video/image_ops.hpp"
#include "core/logger.hpp"

#include <linux/videodev2.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/select.h>
#include <unistd.h>

namespace opencast {

namespace {
std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

int xioctl(int fd, unsigned long req, void* arg) {
    int r = 0;
    do {
        r = ::ioctl(fd, req, arg);
    } while (r == -1 && errno == EINTR);
    return r;
}

bool is_virtual_card(const std::string& card, const std::string& driver) {
    std::string lc = to_lower(card);
    std::string ld = to_lower(driver);
    return ld.find("v4l2loopback") != std::string::npos ||
           lc.find("v4l2loopback") != std::string::npos ||
           lc.find("opencast") != std::string::npos ||
           lc.find("nvbroadcast") != std::string::npos ||
           lc.find("nvidia broadcast") != std::string::npos ||
           lc.find("obs virtual") != std::string::npos;
}
} // namespace

std::vector<VideoDeviceInfo> list_video_devices() {
    std::vector<VideoDeviceInfo> out;
    std::error_code ec;
    if (!std::filesystem::exists("/dev", ec)) return out;

    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator("/dev", ec)) {
        std::string name = entry.path().filename().string();
        if (name.rfind("video", 0) == 0) {
            paths.push_back(entry.path().string());
        }
    }
    std::sort(paths.begin(), paths.end());

    for (const auto& p : paths) {
        int fd = ::open(p.c_str(), O_RDWR | O_NONBLOCK);
        if (fd < 0) fd = ::open(p.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd < 0) continue;

        v4l2_capability cap{};
        if (xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
            VideoDeviceInfo info;
            info.path = p;
            info.card = reinterpret_cast<const char*>(cap.card);
            info.driver = reinterpret_cast<const char*>(cap.driver);
            uint32_t caps = (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps : cap.capabilities;
            info.is_virtual = is_virtual_card(info.card, info.driver);
            info.supports_capture = (caps & V4L2_CAP_VIDEO_CAPTURE) != 0;
            info.supports_output = (caps & V4L2_CAP_VIDEO_OUTPUT) != 0;
            out.push_back(std::move(info));
        }
        ::close(fd);
    }
    return out;
}

std::vector<VideoDeviceInfo> list_physical_cameras() {
    std::vector<VideoDeviceInfo> res;
    for (auto& d : list_video_devices()) {
        if (!d.is_virtual && d.supports_capture) res.push_back(std::move(d));
    }
    return res;
}

std::vector<VideoDeviceInfo> list_loopback_outputs() {
    std::vector<VideoDeviceInfo> res;
    for (auto& d : list_video_devices()) {
        if (d.is_virtual && d.supports_output) res.push_back(std::move(d));
    }
    return res;
}

V4L2Capture::~V4L2Capture() {
    close();
}

bool V4L2Capture::open(const std::string& device, int width, int height, int fps, std::string* err) {
    close();
    if (device.empty()) {
        if (err) *err = "Empty camera device path";
        return false;
    }

    // Retry briefly if device is temporarily busy (EBUSY).
    int fd = -1;
    for (int attempt = 0; attempt < 4; ++attempt) {
        fd = ::open(device.c_str(), O_RDWR | O_NONBLOCK);
        if (fd >= 0) break;
        if (errno != EBUSY) break;
        ::usleep(200000 * (attempt + 1));
    }
    if (fd < 0) {
        if (err) *err = "Failed to open " + device + ": " + std::strerror(errno);
        return false;
    }

    // Try MJPEG -> YUYV -> RGB24
    const uint32_t pref_fmts[] = {V4L2_PIX_FMT_MJPEG, V4L2_PIX_FMT_YUYV, V4L2_PIX_FMT_RGB24};
    bool fmt_ok = false;
    v4l2_format fmt{};
    for (uint32_t pf : pref_fmts) {
        std::memset(&fmt, 0, sizeof(fmt));
        fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        fmt.fmt.pix.width = static_cast<uint32_t>(width);
        fmt.fmt.pix.height = static_cast<uint32_t>(height);
        fmt.fmt.pix.pixelformat = pf;
        fmt.fmt.pix.field = V4L2_FIELD_ANY;
        if (xioctl(fd, VIDIOC_S_FMT, &fmt) == 0 &&
            (fmt.fmt.pix.pixelformat == V4L2_PIX_FMT_MJPEG ||
             fmt.fmt.pix.pixelformat == V4L2_PIX_FMT_YUYV ||
             fmt.fmt.pix.pixelformat == V4L2_PIX_FMT_RGB24)) {
            fmt_ok = true;
            break;
        }
    }
    if (!fmt_ok) {
        if (err) *err = "Unsupported camera pixel format on " + device;
        ::close(fd);
        return false;
    }

    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator = static_cast<uint32_t>(std::max(1, fps));
    xioctl(fd, VIDIOC_S_PARM, &parm);

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count < 2) {
        if (err) *err = "VIDIOC_REQBUFS failed on " + device;
        ::close(fd);
        return false;
    }

    buffers_.resize(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
        v4l2_buffer buf{};
        buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index = i;
        if (xioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) {
            if (err) *err = "VIDIOC_QUERYBUF failed";
            fd_ = fd;
            close();
            return false;
        }
        buffers_[i].length = buf.length;
        buffers_[i].start = ::mmap(nullptr, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, buf.m.offset);
        if (buffers_[i].start == MAP_FAILED) {
            buffers_[i].start = nullptr;
            if (err) *err = "mmap failed";
            fd_ = fd;
            close();
            return false;
        }
        if (xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
            if (err) *err = "VIDIOC_QBUF failed";
            fd_ = fd;
            close();
            return false;
        }
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
        if (err) *err = "VIDIOC_STREAMON failed: " + std::string(std::strerror(errno));
        fd_ = fd;
        close();
        return false;
    }

    fd_ = fd;
    width_ = static_cast<int>(fmt.fmt.pix.width);
    height_ = static_cast<int>(fmt.fmt.pix.height);
    pixfmt_ = fmt.fmt.pix.pixelformat;
    OC_LOG_INFO("v4l2", "Opened camera " + device + " " + std::to_string(width_) + "x" + std::to_string(height_));
    return true;
}

bool V4L2Capture::grab_rgb(std::vector<uint8_t>& rgb_out, int& out_w, int& out_h, std::string* err) {
    if (fd_ < 0) return false;

    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(fd_, &fds);
    struct timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 250000;
    int r = ::select(fd_ + 1, &fds, nullptr, nullptr, &tv);
    if (r <= 0) {
        if (err) *err = (r == 0) ? "Camera timeout" : std::strerror(errno);
        return false;
    }

    v4l2_buffer buf{};
    buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_DQBUF, &buf) < 0) {
        if (err) *err = std::strerror(errno);
        return false;
    }

    bool ok = false;
    if (buf.index < buffers_.size() && buffers_[buf.index].start) {
        const auto* src = static_cast<const uint8_t*>(buffers_[buf.index].start);
        size_t len = buf.bytesused;
        if (pixfmt_ == V4L2_PIX_FMT_MJPEG) {
            ok = img::decode_mjpeg_to_rgb(src, len, rgb_out, out_w, out_h);
        } else if (pixfmt_ == V4L2_PIX_FMT_YUYV) {
            out_w = width_;
            out_h = height_;
            img::yuyv_to_rgb(src, width_, height_, rgb_out);
            ok = true;
        } else if (pixfmt_ == V4L2_PIX_FMT_RGB24) {
            out_w = width_;
            out_h = height_;
            size_t needed = static_cast<size_t>(width_) * static_cast<size_t>(height_) * 3;
            rgb_out.assign(src, src + std::min(len, needed));
            if (rgb_out.size() < needed) rgb_out.resize(needed, 0);
            ok = true;
        }
    }

    xioctl(fd_, VIDIOC_QBUF, &buf);
    if (!ok && err) *err = "Failed to decode camera frame";
    return ok;
}

void V4L2Capture::close() {
    if (fd_ >= 0) {
        v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        xioctl(fd_, VIDIOC_STREAMOFF, &type);
        for (auto& b : buffers_) {
            if (b.start && b.length > 0) ::munmap(b.start, b.length);
        }
        buffers_.clear();
        ::close(fd_);
        fd_ = -1;
    }
    width_ = height_ = 0;
    pixfmt_ = 0;
}

V4L2VirtualOut::~V4L2VirtualOut() {
    close();
}

bool V4L2VirtualOut::open(const std::string& device, int width, int height, std::string* err) {
    close();
    if (device.empty()) {
        if (err) *err = "Empty virtual camera path";
        return false;
    }
    int fd = ::open(device.c_str(), O_RDWR);
    if (fd < 0) {
        if (err) *err = "Failed to open " + device + ": " + std::strerror(errno);
        return false;
    }

    v4l2_format fmt{};
    fmt.type = V4L2_BUF_TYPE_VIDEO_OUTPUT;
    fmt.fmt.pix.width = static_cast<uint32_t>(width);
    fmt.fmt.pix.height = static_cast<uint32_t>(height);
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.sizeimage = static_cast<uint32_t>(width * height * 2);
    fmt.fmt.pix.bytesperline = static_cast<uint32_t>(width * 2);
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
    if (xioctl(fd, VIDIOC_S_FMT, &fmt) < 0) {
        if (err) *err = "VIDIOC_S_FMT failed on " + device + ": " + std::strerror(errno);
        ::close(fd);
        return false;
    }

    fd_ = fd;
    width_ = static_cast<int>(fmt.fmt.pix.width);
    height_ = static_cast<int>(fmt.fmt.pix.height);
    OC_LOG_INFO("v4l2", "Opened virtual camera output " + device + " " +
                        std::to_string(width_) + "x" + std::to_string(height_) + " YUYV");
    return true;
}

bool V4L2VirtualOut::write_rgb(const uint8_t* rgb, int width, int height, std::string* err) {
    if (fd_ < 0 || !rgb) return false;
    std::vector<uint8_t> resized;
    const uint8_t* src = rgb;
    if (width != width_ || height != height_) {
        img::resize_rgb_bilinear(rgb, width, height, resized, width_, height_);
        src = resized.data();
    }
    img::rgb_to_yuyv(src, width_, height_, yuyv_buf_);
    ssize_t written = ::write(fd_, yuyv_buf_.data(), yuyv_buf_.size());
    if (written != static_cast<ssize_t>(yuyv_buf_.size())) {
        if (err) *err = std::strerror(errno);
        return false;
    }
    return true;
}

void V4L2VirtualOut::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    width_ = height_ = 0;
    yuyv_buf_.clear();
}

} // namespace opencast
