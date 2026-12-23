#include "video/image_ops.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <mutex>

namespace opencast::img {

namespace {
inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(std::clamp(v, 0, 255));
}

inline uint8_t clamp_u8f(float v) {
    return static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
}

// Optional TurboJPEG dynamic loader
struct TurboJpegApi {
    void* lib = nullptr;
    void* (*init_decompress)() = nullptr;
    int (*decompress_header)(void*, const unsigned char*, unsigned long, int*, int*, int*, int*) = nullptr;
    int (*decompress2)(void*, const unsigned char*, unsigned long, unsigned char*, int, int, int, int, int) = nullptr;
    int (*destroy)(void*) = nullptr;
};

std::mutex g_tj_mutex;
TurboJpegApi g_tj;
bool g_tj_tried = false;

bool load_turbojpeg() {
    std::lock_guard<std::mutex> lock(g_tj_mutex);
    if (g_tj_tried) return g_tj.lib != nullptr;
    g_tj_tried = true;
    void* lib = ::dlopen("libturbojpeg.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
    g_tj.init_decompress = reinterpret_cast<decltype(g_tj.init_decompress)>(::dlsym(lib, "tjInitDecompress"));
    g_tj.decompress_header = reinterpret_cast<decltype(g_tj.decompress_header)>(::dlsym(lib, "tjDecompressHeader3"));
    g_tj.decompress2 = reinterpret_cast<decltype(g_tj.decompress2)>(::dlsym(lib, "tjDecompress2"));
    g_tj.destroy = reinterpret_cast<decltype(g_tj.destroy)>(::dlsym(lib, "tjDestroy"));
    if (!g_tj.init_decompress || !g_tj.decompress_header || !g_tj.decompress2 || !g_tj.destroy) {
        ::dlclose(lib);
        return false;
    }
    g_tj.lib = lib;
    return true;
}

void box_blur_h_rgb(const uint8_t* src, uint8_t* dst, int w, int h, int r) {
    if (r <= 0) {
        std::memcpy(dst, src, static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
        return;
    }
    float inv = 1.0f / static_cast<float>(2 * r + 1);
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = src + static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        uint8_t* out = dst + static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
        int sr = 0, sg = 0, sb = 0;
        for (int i = -r; i <= r; ++i) {
            int x = std::clamp(i, 0, w - 1);
            sr += row[x * 3 + 0];
            sg += row[x * 3 + 1];
            sb += row[x * 3 + 2];
        }
        for (int x = 0; x < w; ++x) {
            out[x * 3 + 0] = clamp_u8f(static_cast<float>(sr) * inv);
            out[x * 3 + 1] = clamp_u8f(static_cast<float>(sg) * inv);
            out[x * 3 + 2] = clamp_u8f(static_cast<float>(sb) * inv);
            int x_sub = std::clamp(x - r, 0, w - 1);
            int x_add = std::clamp(x + r + 1, 0, w - 1);
            sr += row[x_add * 3 + 0] - row[x_sub * 3 + 0];
            sg += row[x_add * 3 + 1] - row[x_sub * 3 + 1];
            sb += row[x_add * 3 + 2] - row[x_sub * 3 + 2];
        }
    }
}

void box_blur_v_rgb(const uint8_t* src, uint8_t* dst, int w, int h, int r) {
    if (r <= 0) {
        std::memcpy(dst, src, static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
        return;
    }
    float inv = 1.0f / static_cast<float>(2 * r + 1);
    size_t stride = static_cast<size_t>(w) * 3;
    for (int x = 0; x < w; ++x) {
        int off = x * 3;
        int sr = 0, sg = 0, sb = 0;
        for (int i = -r; i <= r; ++i) {
            int y = std::clamp(i, 0, h - 1);
            sr += src[static_cast<size_t>(y) * stride + off + 0];
            sg += src[static_cast<size_t>(y) * stride + off + 1];
            sb += src[static_cast<size_t>(y) * stride + off + 2];
        }
        for (int y = 0; y < h; ++y) {
            dst[static_cast<size_t>(y) * stride + off + 0] = clamp_u8f(static_cast<float>(sr) * inv);
            dst[static_cast<size_t>(y) * stride + off + 1] = clamp_u8f(static_cast<float>(sg) * inv);
            dst[static_cast<size_t>(y) * stride + off + 2] = clamp_u8f(static_cast<float>(sb) * inv);
            int y_sub = std::clamp(y - r, 0, h - 1);
            int y_add = std::clamp(y + r + 1, 0, h - 1);
            sr += src[static_cast<size_t>(y_add) * stride + off + 0] - src[static_cast<size_t>(y_sub) * stride + off + 0];
            sg += src[static_cast<size_t>(y_add) * stride + off + 1] - src[static_cast<size_t>(y_sub) * stride + off + 1];
            sb += src[static_cast<size_t>(y_add) * stride + off + 2] - src[static_cast<size_t>(y_sub) * stride + off + 2];
        }
    }
}

void box_blur_h_gray(const float* src, float* dst, int w, int h, int r) {
    if (r <= 0) {
        std::memcpy(dst, src, static_cast<size_t>(w) * static_cast<size_t>(h) * sizeof(float));
        return;
    }
    float inv = 1.0f / static_cast<float>(2 * r + 1);
    for (int y = 0; y < h; ++y) {
        const float* row = src + static_cast<size_t>(y) * static_cast<size_t>(w);
        float* out = dst + static_cast<size_t>(y) * static_cast<size_t>(w);
        float sum = 0.0f;
        for (int i = -r; i <= r; ++i) sum += row[std::clamp(i, 0, w - 1)];
        for (int x = 0; x < w; ++x) {
            out[x] = sum * inv;
            sum += row[std::clamp(x + r + 1, 0, w - 1)] - row[std::clamp(x - r, 0, w - 1)];
        }
    }
}

void box_blur_v_gray(const float* src, float* dst, int w, int h, int r) {
    if (r <= 0) {
        std::memcpy(dst, src, static_cast<size_t>(w) * static_cast<size_t>(h) * sizeof(float));
        return;
    }
    float inv = 1.0f / static_cast<float>(2 * r + 1);
    for (int x = 0; x < w; ++x) {
        float sum = 0.0f;
        for (int i = -r; i <= r; ++i) sum += src[static_cast<size_t>(std::clamp(i, 0, h - 1)) * w + x];
        for (int y = 0; y < h; ++y) {
            dst[static_cast<size_t>(y) * w + x] = sum * inv;
            sum += src[static_cast<size_t>(std::clamp(y + r + 1, 0, h - 1)) * w + x] -
                   src[static_cast<size_t>(std::clamp(y - r, 0, h - 1)) * w + x];
        }
    }
}

void morph_dilate_erode(std::vector<float>& alpha, int w, int h, int radius_signed) {
    if (radius_signed == 0) return;
    bool dilate = radius_signed > 0;
    int r = std::min(6, std::abs(radius_signed));
    std::vector<float> tmp(alpha.size());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float v = dilate ? 0.0f : 1.0f;
            for (int dx = -r; dx <= r; ++dx) {
                float s = alpha[static_cast<size_t>(y) * w + std::clamp(x + dx, 0, w - 1)];
                v = dilate ? std::max(v, s) : std::min(v, s);
            }
            tmp[static_cast<size_t>(y) * w + x] = v;
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            float v = dilate ? 0.0f : 1.0f;
            for (int dy = -r; dy <= r; ++dy) {
                float s = tmp[static_cast<size_t>(std::clamp(y + dy, 0, h - 1)) * w + x];
                v = dilate ? std::max(v, s) : std::min(v, s);
            }
            alpha[static_cast<size_t>(y) * w + x] = v;
        }
    }
}

} // namespace

bool decode_mjpeg_to_rgb(const uint8_t* data, size_t size,
                         std::vector<uint8_t>& rgb_out, int& out_w, int& out_h) {
    if (!data || size == 0) return false;
    if (load_turbojpeg()) {
        void* h = g_tj.init_decompress();
        if (h) {
            int w = 0, ht = 0, subsamp = 0, cs = 0;
            if (g_tj.decompress_header(h, data, static_cast<unsigned long>(size), &w, &ht, &subsamp, &cs) == 0 &&
                w > 0 && ht > 0) {
                rgb_out.resize(static_cast<size_t>(w) * static_cast<size_t>(ht) * 3);
                // TJPF_RGB == 0
                if (g_tj.decompress2(h, data, static_cast<unsigned long>(size),
                                     rgb_out.data(), w, 0, ht, 0, 0) == 0) {
                    out_w = w;
                    out_h = ht;
                    g_tj.destroy(h);
                    return true;
                }
            }
            g_tj.destroy(h);
        }
    }
    int w = 0, ht = 0, comp = 0;
    unsigned char* img = stbi_load_from_memory(data, static_cast<int>(size), &w, &ht, &comp, 3);
    if (!img) return false;
    out_w = w;
    out_h = ht;
    rgb_out.assign(img, img + static_cast<size_t>(w) * static_cast<size_t>(ht) * 3);
    stbi_image_free(img);
    return true;
}

bool load_image_rgb(const std::string& path,
                    std::vector<uint8_t>& rgb_out, int& out_w, int& out_h) {
    int w = 0, ht = 0, comp = 0;
    unsigned char* img = stbi_load(path.c_str(), &w, &ht, &comp, 3);
    if (!img) return false;
    out_w = w;
    out_h = ht;
    rgb_out.assign(img, img + static_cast<size_t>(w) * static_cast<size_t>(ht) * 3);
    stbi_image_free(img);
    return true;
}

bool load_background_cover(const std::string& path, int dst_w, int dst_h,
                           std::vector<uint8_t>& rgb_out) {
    std::vector<uint8_t> raw;
    int sw = 0, sh = 0;
    if (!load_image_rgb(path, raw, sw, sh) || sw <= 0 || sh <= 0) return false;

    float scale = std::max(static_cast<float>(dst_w) / sw, static_cast<float>(dst_h) / sh);
    int rw = std::max(dst_w, static_cast<int>(std::round(sw * scale)));
    int rh = std::max(dst_h, static_cast<int>(std::round(sh * scale)));
    std::vector<uint8_t> scaled;
    resize_rgb_bilinear(raw.data(), sw, sh, scaled, rw, rh);

    int ox = (rw - dst_w) / 2;
    int oy = (rh - dst_h) / 2;
    rgb_out.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3);
    for (int y = 0; y < dst_h; ++y) {
        std::memcpy(rgb_out.data() + static_cast<size_t>(y) * dst_w * 3,
                    scaled.data() + (static_cast<size_t>(y + oy) * rw + ox) * 3,
                    static_cast<size_t>(dst_w) * 3);
    }
    return true;
}

void yuyv_to_rgb(const uint8_t* yuyv, int w, int h, std::vector<uint8_t>& rgb_out) {
    rgb_out.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    size_t pairs = static_cast<size_t>(w) * static_cast<size_t>(h) / 2;
    for (size_t i = 0; i < pairs; ++i) {
        int y0 = static_cast<int>(yuyv[i * 4 + 0]) - 16;
        int u  = static_cast<int>(yuyv[i * 4 + 1]) - 128;
        int y1 = static_cast<int>(yuyv[i * 4 + 2]) - 16;
        int v  = static_cast<int>(yuyv[i * 4 + 3]) - 128;
        int c0 = std::max(0, y0) * 298;
        int c1 = std::max(0, y1) * 298;
        rgb_out[i * 6 + 0] = clamp_u8((c0 + 409 * v + 128) >> 8);
        rgb_out[i * 6 + 1] = clamp_u8((c0 - 100 * u - 208 * v + 128) >> 8);
        rgb_out[i * 6 + 2] = clamp_u8((c0 + 516 * u + 128) >> 8);
        rgb_out[i * 6 + 3] = clamp_u8((c1 + 409 * v + 128) >> 8);
        rgb_out[i * 6 + 4] = clamp_u8((c1 - 100 * u - 208 * v + 128) >> 8);
        rgb_out[i * 6 + 5] = clamp_u8((c1 + 516 * u + 128) >> 8);
    }
}

void rgb_to_yuyv(const uint8_t* rgb, int w, int h, std::vector<uint8_t>& yuyv_out) {
    int ew = w & ~1;
    yuyv_out.resize(static_cast<size_t>(ew) * static_cast<size_t>(h) * 2);
    for (int y = 0; y < h; ++y) {
        const uint8_t* rrow = rgb + static_cast<size_t>(y) * w * 3;
        uint8_t* yrow = yuyv_out.data() + static_cast<size_t>(y) * ew * 2;
        for (int x = 0; x < ew; x += 2) {
            int r0 = rrow[x * 3 + 0], g0 = rrow[x * 3 + 1], b0 = rrow[x * 3 + 2];
            int r1 = rrow[(x + 1) * 3 + 0], g1 = rrow[(x + 1) * 3 + 1], b1 = rrow[(x + 1) * 3 + 2];
            int Y0 = ((66 * r0 + 129 * g0 + 25 * b0 + 128) >> 8) + 16;
            int Y1 = ((66 * r1 + 129 * g1 + 25 * b1 + 128) >> 8) + 16;
            int rm = (r0 + r1) >> 1, gm = (g0 + g1) >> 1, bm = (b0 + b1) >> 1;
            int U = ((-38 * rm - 74 * gm + 112 * bm + 128) >> 8) + 128;
            int V = ((112 * rm - 94 * gm - 18 * bm + 128) >> 8) + 128;
            yrow[x * 2 + 0] = clamp_u8(Y0);
            yrow[x * 2 + 1] = clamp_u8(U);
            yrow[x * 2 + 2] = clamp_u8(Y1);
            yrow[x * 2 + 3] = clamp_u8(V);
        }
    }
}

void resize_rgb_bilinear(const uint8_t* src, int sw, int sh,
                         std::vector<uint8_t>& dst, int dw, int dh) {
    dst.resize(static_cast<size_t>(dw) * static_cast<size_t>(dh) * 3);
    if (sw == dw && sh == dh) {
        std::memcpy(dst.data(), src, dst.size());
        return;
    }
    float sx = static_cast<float>(sw) / static_cast<float>(dw);
    float sy = static_cast<float>(sh) / static_cast<float>(dh);
    for (int y = 0; y < dh; ++y) {
        float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, sh - 1);
        int y1 = std::min(y0 + 1, sh - 1);
        float wy = std::clamp(fy - y0, 0.0f, 1.0f);
        for (int x = 0; x < dw; ++x) {
            float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
            int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, sw - 1);
            int x1 = std::min(x0 + 1, sw - 1);
            float wx = std::clamp(fx - x0, 0.0f, 1.0f);
            const uint8_t* p00 = src + (static_cast<size_t>(y0) * sw + x0) * 3;
            const uint8_t* p01 = src + (static_cast<size_t>(y0) * sw + x1) * 3;
            const uint8_t* p10 = src + (static_cast<size_t>(y1) * sw + x0) * 3;
            const uint8_t* p11 = src + (static_cast<size_t>(y1) * sw + x1) * 3;
            uint8_t* out = dst.data() + (static_cast<size_t>(y) * dw + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float top = p00[c] * (1.0f - wx) + p01[c] * wx;
                float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
                out[c] = clamp_u8f(top * (1.0f - wy) + bot * wy);
            }
        }
    }
}

void resize_gray_bilinear(const float* src, int sw, int sh,
                          std::vector<float>& dst, int dw, int dh) {
    dst.resize(static_cast<size_t>(dw) * static_cast<size_t>(dh));
    if (sw == dw && sh == dh) {
        std::memcpy(dst.data(), src, dst.size() * sizeof(float));
        return;
    }
    float sx = static_cast<float>(sw) / static_cast<float>(dw);
    float sy = static_cast<float>(sh) / static_cast<float>(dh);
    for (int y = 0; y < dh; ++y) {
        float fy = (static_cast<float>(y) + 0.5f) * sy - 0.5f;
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, sh - 1);
        int y1 = std::min(y0 + 1, sh - 1);
        float wy = std::clamp(fy - y0, 0.0f, 1.0f);
        for (int x = 0; x < dw; ++x) {
            float fx = (static_cast<float>(x) + 0.5f) * sx - 0.5f;
            int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, sw - 1);
            int x1 = std::min(x0 + 1, sw - 1);
            float wx = std::clamp(fx - x0, 0.0f, 1.0f);
            float top = src[y0 * sw + x0] * (1.0f - wx) + src[y0 * sw + x1] * wx;
            float bot = src[y1 * sw + x0] * (1.0f - wx) + src[y1 * sw + x1] * wx;
            dst[y * dw + x] = top * (1.0f - wy) + bot * wy;
        }
    }
}

void mirror_rgb_inplace(uint8_t* rgb, int w, int h) {
    for (int y = 0; y < h; ++y) {
        uint8_t* row = rgb + static_cast<size_t>(y) * w * 3;
        for (int x = 0; x < w / 2; ++x) {
            int rx = w - 1 - x;
            for (int c = 0; c < 3; ++c) {
                std::swap(row[x * 3 + c], row[rx * 3 + c]);
            }
        }
    }
}

void blur_rgb_fast(const uint8_t* src, int w, int h, int radius, std::vector<uint8_t>& dst) {
    size_t n = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
    dst.resize(n);
    if (radius <= 0) {
        std::memcpy(dst.data(), src, n);
        return;
    }
    int r = std::clamp(radius, 1, 60);
    // 3 separable box passes approximate a Gaussian kernel smoothly in O(N).
    std::vector<uint8_t> tmp(n);
    box_blur_h_rgb(src, tmp.data(), w, h, r);
    box_blur_v_rgb(tmp.data(), dst.data(), w, h, r);
    box_blur_h_rgb(dst.data(), tmp.data(), w, h, r);
    box_blur_v_rgb(tmp.data(), dst.data(), w, h, r);
    box_blur_h_rgb(dst.data(), tmp.data(), w, h, r);
    box_blur_v_rgb(tmp.data(), dst.data(), w, h, r);
}

void blur_gray_fast(const float* src, int w, int h, int radius, std::vector<float>& dst) {
    size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    dst.resize(n);
    if (radius <= 0) {
        std::memcpy(dst.data(), src, n * sizeof(float));
        return;
    }
    int r = std::clamp(radius, 1, 24);
    std::vector<float> tmp(n);
    box_blur_h_gray(src, tmp.data(), w, h, r);
    box_blur_v_gray(tmp.data(), dst.data(), w, h, r);
    box_blur_h_gray(dst.data(), tmp.data(), w, h, r);
    box_blur_v_gray(tmp.data(), dst.data(), w, h, r);
}

void refine_alpha(std::vector<float>& alpha, int w, int h,
                  std::vector<float>& prev_alpha,
                  float threshold, float softness, int dilate_px, float temporal_smooth) {
    if (alpha.size() != static_cast<size_t>(w) * static_cast<size_t>(h)) return;

    // Sigmoid contrast shaping around threshold
    float k = 14.0f * (1.0f - std::clamp(softness, 0.0f, 0.9f)) + 3.0f;
    for (float& a : alpha) {
        float x = std::clamp(a, 0.0f, 1.0f);
        float z = std::clamp((x - threshold) * k, -16.0f, 16.0f);
        a = 1.0f / (1.0f + std::exp(-z));
    }

    if (dilate_px != 0) {
        morph_dilate_erode(alpha, w, h, dilate_px);
    }

    if (softness > 0.05f) {
        int r = std::max(1, static_cast<int>(softness * 4.0f));
        std::vector<float> blurred;
        blur_gray_fast(alpha.data(), w, h, r, blurred);
        alpha.swap(blurred);
    }

    if (prev_alpha.size() == alpha.size() && temporal_smooth > 0.001f) {
        float keep = std::clamp(temporal_smooth, 0.0f, 0.95f);
        float cur = 1.0f - keep;
        for (size_t i = 0; i < alpha.size(); ++i) {
            alpha[i] = keep * prev_alpha[i] + cur * alpha[i];
        }
    }
    prev_alpha = alpha;
}

void composite_background(const uint8_t* fg_rgb,
                          const float* alpha,
                          int w, int h,
                          BgMode mode,
                          float blur_strength,
                          const std::array<unsigned char, 3>& bg_color,
                          const uint8_t* custom_bg_rgb,
                          std::vector<uint8_t>& out_rgb) {
    size_t pixels = static_cast<size_t>(w) * static_cast<size_t>(h);
    out_rgb.resize(pixels * 3);
    if (mode == BgMode::Off || !alpha) {
        std::memcpy(out_rgb.data(), fg_rgb, pixels * 3);
        return;
    }

    std::vector<uint8_t> blurred;
    const uint8_t* bg_ptr = nullptr;
    if (mode == BgMode::Blur) {
        // Blur at half resolution for speed and smooth bokeh.
        int bw = std::max(1, w / 2);
        int bh = std::max(1, h / 2);
        std::vector<uint8_t> half, half_blur;
        resize_rgb_bilinear(fg_rgb, w, h, half, bw, bh);
        int rad = std::max(1, static_cast<int>(std::round(blur_strength * 14.0f)));
        blur_rgb_fast(half.data(), bw, bh, rad, half_blur);
        resize_rgb_bilinear(half_blur.data(), bw, bh, blurred, w, h);
        bg_ptr = blurred.data();
    } else if (mode == BgMode::Replace && custom_bg_rgb) {
        bg_ptr = custom_bg_rgb;
    }

    for (size_t i = 0; i < pixels; ++i) {
        float a = std::clamp(alpha[i], 0.0f, 1.0f);
        float ia = 1.0f - a;
        uint8_t br = bg_color[0], bg = bg_color[1], bb = bg_color[2];
        if (bg_ptr) {
            br = bg_ptr[i * 3 + 0];
            bg = bg_ptr[i * 3 + 1];
            bb = bg_ptr[i * 3 + 2];
        }
        out_rgb[i * 3 + 0] = clamp_u8f(fg_rgb[i * 3 + 0] * a + br * ia);
        out_rgb[i * 3 + 1] = clamp_u8f(fg_rgb[i * 3 + 1] * a + bg * ia);
        out_rgb[i * 3 + 2] = clamp_u8f(fg_rgb[i * 3 + 2] * a + bb * ia);
    }
}

void apply_split_compare(const uint8_t* orig_rgb, uint8_t* proc_rgb, int w, int h, float split_pos) {
    if (!orig_rgb || !proc_rgb || split_pos <= 0.005f || split_pos >= 0.995f) return;
    int split_x = std::clamp(static_cast<int>(split_pos * w), 1, w - 1);
    for (int y = 0; y < h; ++y) {
        std::memcpy(proc_rgb + static_cast<size_t>(y) * w * 3,
                    orig_rgb + static_cast<size_t>(y) * w * 3,
                    static_cast<size_t>(split_x) * 3);
        for (int dx = -1; dx <= 1; ++dx) {
            int lx = std::clamp(split_x + dx, 0, w - 1);
            uint8_t* p = proc_rgb + (static_cast<size_t>(y) * w + lx) * 3;
            p[0] = 118; p[1] = 220; p[2] = 130;
        }
    }
}

void generate_test_frame(std::vector<uint8_t>& rgb_out, int w, int h, double time_sec) {
    rgb_out.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    float sway = static_cast<float>(std::sin(time_sec * 1.1) * w * 0.06);
    float cx = w * 0.5f + sway;
    float cy = h * 0.43f + static_cast<float>(std::sin(time_sec * 0.7) * h * 0.02);
    float head_rx = h * 0.135f;
    float head_ry = h * 0.18f;

    for (int y = 0; y < h; ++y) {
        float ny = static_cast<float>(y) / static_cast<float>(h);
        for (int x = 0; x < w; ++x) {
            float nx = static_cast<float>(x) / static_cast<float>(w);
            // Studio bookshelf / grid gradient background
            float grid = ((x / 48 + y / 48) % 2 == 0) ? 1.0f : 0.90f;
            float lamp = std::exp(-((nx - 0.18f) * (nx - 0.18f) + (ny - 0.25f) * (ny - 0.25f)) * 12.0f);
            float r = (24.0f + ny * 32.0f + lamp * 115.0f) * grid;
            float g = (30.0f + ny * 38.0f + lamp * 92.0f) * grid;
            float b = (44.0f + nx * 38.0f + lamp * 52.0f) * grid;

            // Torso / shoulders silhouette
            float tx = (x - cx) / (h * 0.34f);
            float ty = (y - (cy + h * 0.46f)) / (h * 0.38f);
            if (tx * tx + ty * ty < 1.0f && y > cy + h * 0.13f) {
                r = 38.0f + (1.0f - std::abs(tx)) * 28.0f;
                g = 62.0f + (1.0f - std::abs(tx)) * 38.0f;
                b = 90.0f + (1.0f - std::abs(tx)) * 45.0f;
            }

            // Head ellipse (soft warm skin tone so face detectors/relight react sensibly)
            float hx = (x - cx) / head_rx;
            float hy = (y - cy) / head_ry;
            float hd = hx * hx + hy * hy;
            if (hd < 1.0f) {
                float shade = 0.85f + 0.15f * (1.0f - hd);
                r = 212.0f * shade;
                g = 172.0f * shade;
                b = 148.0f * shade;
                // Eyes
                float ex_l = (x - (cx - head_rx * 0.35f)) / (head_rx * 0.13f);
                float ex_r = (x - (cx + head_rx * 0.35f)) / (head_rx * 0.13f);
                float ey = (y - (cy - head_ry * 0.12f)) / (head_ry * 0.08f);
                if (ex_l * ex_l + ey * ey < 1.0f || ex_r * ex_r + ey * ey < 1.0f) {
                    r = 36.0f; g = 34.0f; b = 38.0f;
                }
                // Mouth arc
                float mx = (x - cx) / (head_rx * 0.30f);
                float my = (y - (cy + head_ry * 0.38f)) / (head_ry * 0.08f);
                if (mx * mx + my * my < 1.0f && my > -0.2f) {
                    r = 165.0f; g = 98.0f; b = 96.0f;
                }
            }

            uint8_t* p = rgb_out.data() + (static_cast<size_t>(y) * w + x) * 3;
            p[0] = clamp_u8f(r);
            p[1] = clamp_u8f(g);
            p[2] = clamp_u8f(b);
        }
    }
}

} // namespace opencast::img
