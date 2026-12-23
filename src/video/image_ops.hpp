#pragma once

#include "core/config.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace opencast::img {

// Fast MJPEG decode via dlopen("libturbojpeg.so.0") with stb_image fallback.
bool decode_mjpeg_to_rgb(const uint8_t* data, size_t size,
                         std::vector<uint8_t>& rgb_out, int& out_w, int& out_h);

bool load_image_rgb(const std::string& path,
                    std::vector<uint8_t>& rgb_out, int& out_w, int& out_h);

bool load_background_cover(const std::string& path, int dst_w, int dst_h,
                           std::vector<uint8_t>& rgb_out);

void yuyv_to_rgb(const uint8_t* yuyv, int w, int h, std::vector<uint8_t>& rgb_out);
void rgb_to_yuyv(const uint8_t* rgb, int w, int h, std::vector<uint8_t>& yuyv_out);

void resize_rgb_bilinear(const uint8_t* src, int sw, int sh,
                         std::vector<uint8_t>& dst, int dw, int dh);

void resize_gray_bilinear(const float* src, int sw, int sh,
                          std::vector<float>& dst, int dw, int dh);

void mirror_rgb_inplace(uint8_t* rgb, int w, int h);

// O(N) 3-pass separable running-sum box blur approximating Gaussian blur.
void blur_rgb_fast(const uint8_t* src, int w, int h, int radius, std::vector<uint8_t>& dst);
void blur_gray_fast(const float* src, int w, int h, int radius, std::vector<float>& dst);

void refine_alpha(std::vector<float>& alpha, int w, int h,
                  std::vector<float>& prev_alpha,
                  float threshold, float softness, int dilate_px, float temporal_smooth);

void composite_background(const uint8_t* fg_rgb,
                          const float* alpha,
                          int w, int h,
                          BgMode mode,
                          float blur_strength,
                          const std::array<unsigned char, 3>& bg_color,
                          const uint8_t* custom_bg_rgb,
                          std::vector<uint8_t>& out_rgb);

void apply_split_compare(const uint8_t* orig_rgb, uint8_t* proc_rgb, int w, int h, float split_pos);

// Generates a synthetic studio webcam frame (portrait silhouette + gradient studio backdrop).
void generate_test_frame(std::vector<uint8_t>& rgb_out, int w, int h, double time_sec);

} // namespace opencast::img
