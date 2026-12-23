#pragma once

#include <cstdint>
#include <string>

namespace opencast {

struct GlFuncs {
    void (*viewport)(int, int, int, int) = nullptr;
    void (*clear_color)(float, float, float, float) = nullptr;
    void (*clear)(unsigned int) = nullptr;
    void (*gen_textures)(int, unsigned int*) = nullptr;
    void (*bind_texture)(unsigned int, unsigned int) = nullptr;
    void (*tex_parameteri)(unsigned int, unsigned int, int) = nullptr;
    void (*tex_image_2d)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void*) = nullptr;
    void (*tex_sub_image_2d)(unsigned int, int, int, int, int, int, unsigned int, unsigned int, const void*) = nullptr;
    void (*delete_textures)(int, const unsigned int*) = nullptr;
    void (*pixel_storei)(unsigned int, int) = nullptr;
};

// Self-contained X11 + GLX window backend using dlopen("libGLX.so.0") / ("libGL.so.1").
// Requires only standard Xlib dev headers — no <GL/gl.h> or <GL/glx.h>.
class X11GlWindow {
public:
    X11GlWindow() = default;
    ~X11GlWindow();

    X11GlWindow(const X11GlWindow&) = delete;
    X11GlWindow& operator=(const X11GlWindow&) = delete;

    bool create(const std::string& title, int width, int height, std::string* err = nullptr);
    void destroy();

    bool poll_events(); // Returns false when window close requested.
    void swap_buffers();
    void get_size(int& w, int& h) const { w = width_; h = height_; }
    const GlFuncs& gl() const { return gl_; }

private:
    void* display_ = nullptr;   // Display*
    unsigned long window_ = 0;  // Window
    unsigned long wm_delete_ = 0;
    void* glx_lib_ = nullptr;
    void* gl_lib_ = nullptr;
    void* glx_ctx_ = nullptr;
    void (*glx_swap_)(void*, unsigned long) = nullptr;
    void (*glx_destroy_ctx_)(void*, void*) = nullptr;
    int (*glx_make_current_)(void*, unsigned long, void*) = nullptr;

    GlFuncs gl_;
    int width_ = 1280;
    int height_ = 760;
    bool should_close_ = false;
    double last_time_ = 0.0;
};

} // namespace opencast
