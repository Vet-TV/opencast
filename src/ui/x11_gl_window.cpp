#include "ui/x11_gl_window.hpp"

#include <imgui.h>

#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>

#include <chrono>
#include <dlfcn.h>
#include <vector>

namespace opencast {

namespace {
// Standard GLX constants (from Khronos GLX 1.3 spec)
constexpr int kGLX_X_RENDERABLE    = 0x8012;
constexpr int kGLX_DRAWABLE_TYPE   = 0x8010;
constexpr int kGLX_RENDER_TYPE     = 0x8011;
constexpr int kGLX_X_VISUAL_TYPE   = 0x22;
constexpr int kGLX_RED_SIZE        = 8;
constexpr int kGLX_GREEN_SIZE      = 9;
constexpr int kGLX_BLUE_SIZE       = 10;
constexpr int kGLX_ALPHA_SIZE      = 11;
constexpr int kGLX_DEPTH_SIZE      = 12;
constexpr int kGLX_STENCIL_SIZE    = 13;
constexpr int kGLX_DOUBLEBUFFER    = 5;
constexpr int kGLX_WINDOW_BIT      = 0x00000001;
constexpr int kGLX_RGBA_BIT        = 0x00000001;
constexpr int kGLX_TRUE_COLOR      = 0x8002;
constexpr int kGLX_CONTEXT_MAJOR_VERSION_ARB = 0x2091;
constexpr int kGLX_CONTEXT_MINOR_VERSION_ARB = 0x2092;
constexpr int kGLX_CONTEXT_PROFILE_MASK_ARB  = 0x9126;
constexpr int kGLX_CONTEXT_CORE_PROFILE_BIT_ARB = 0x00000001;

using GLXFBConfigPtr = void*;
using glXChooseFBConfig_t = GLXFBConfigPtr* (*)(Display*, int, const int*, int*);
using glXGetVisualFromFBConfig_t = XVisualInfo* (*)(Display*, GLXFBConfigPtr);
using glXGetProcAddressARB_t = void* (*)(const unsigned char*);
using glXCreateContextAttribsARB_t = void* (*)(Display*, GLXFBConfigPtr, void*, int, const int*);
using glXCreateNewContext_t = void* (*)(Display*, GLXFBConfigPtr, int, void*, int);
using glXMakeCurrent_t = int (*)(Display*, unsigned long, void*);
using glXSwapBuffers_t = void (*)(Display*, unsigned long);
using glXDestroyContext_t = void (*)(Display*, void*);
using glXSwapIntervalEXT_t = void (*)(Display*, unsigned long, int);

double monotonic_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

ImGuiKey x11_key_to_imgui(KeySym ks) {
    switch (ks) {
        case XK_Tab:        return ImGuiKey_Tab;
        case XK_Left:       return ImGuiKey_LeftArrow;
        case XK_Right:      return ImGuiKey_RightArrow;
        case XK_Up:         return ImGuiKey_UpArrow;
        case XK_Down:       return ImGuiKey_DownArrow;
        case XK_Page_Up:    return ImGuiKey_PageUp;
        case XK_Page_Down:  return ImGuiKey_PageDown;
        case XK_Home:       return ImGuiKey_Home;
        case XK_End:        return ImGuiKey_End;
        case XK_Insert:     return ImGuiKey_Insert;
        case XK_Delete:     return ImGuiKey_Delete;
        case XK_BackSpace:  return ImGuiKey_Backspace;
        case XK_space:      return ImGuiKey_Space;
        case XK_Return:     return ImGuiKey_Enter;
        case XK_Escape:     return ImGuiKey_Escape;
        case XK_Shift_L:    return ImGuiKey_LeftShift;
        case XK_Shift_R:    return ImGuiKey_RightShift;
        case XK_Control_L:  return ImGuiKey_LeftCtrl;
        case XK_Control_R:  return ImGuiKey_RightCtrl;
        case XK_Alt_L:      return ImGuiKey_LeftAlt;
        case XK_Alt_R:      return ImGuiKey_RightAlt;
        default: break;
    }
    if (ks >= XK_a && ks <= XK_z) return static_cast<ImGuiKey>(ImGuiKey_A + (ks - XK_a));
    if (ks >= XK_A && ks <= XK_Z) return static_cast<ImGuiKey>(ImGuiKey_A + (ks - XK_A));
    if (ks >= XK_0 && ks <= XK_9) return static_cast<ImGuiKey>(ImGuiKey_0 + (ks - XK_0));
    return ImGuiKey_None;
}

void* resolve_gl_sym(glXGetProcAddressARB_t gpa, void* gl_lib, const char* name) {
    void* p = gpa ? gpa(reinterpret_cast<const unsigned char*>(name)) : nullptr;
    if (!p && gl_lib) p = ::dlsym(gl_lib, name);
    return p;
}
} // namespace

X11GlWindow::~X11GlWindow() {
    destroy();
}

bool X11GlWindow::create(const std::string& title, int width, int height, std::string* err) {
    destroy();

    Display* dpy = ::XOpenDisplay(nullptr);
    if (!dpy) {
        if (err) *err = "Failed to open X11 display (DISPLAY not set or unreachable)";
        return false;
    }

    glx_lib_ = ::dlopen("libGLX.so.0", RTLD_LAZY | RTLD_GLOBAL);
    if (!glx_lib_) glx_lib_ = ::dlopen("libGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
    gl_lib_ = ::dlopen("libGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!glx_lib_ || !gl_lib_) {
        if (err) *err = "Failed to load libGLX.so.0 / libGL.so.1";
        ::XCloseDisplay(dpy);
        return false;
    }

    auto fn_choose = reinterpret_cast<glXChooseFBConfig_t>(::dlsym(glx_lib_, "glXChooseFBConfig"));
    auto fn_visual = reinterpret_cast<glXGetVisualFromFBConfig_t>(::dlsym(glx_lib_, "glXGetVisualFromFBConfig"));
    auto fn_gpa = reinterpret_cast<glXGetProcAddressARB_t>(::dlsym(glx_lib_, "glXGetProcAddressARB"));
    auto fn_new_ctx = reinterpret_cast<glXCreateNewContext_t>(::dlsym(glx_lib_, "glXCreateNewContext"));
    auto fn_mc = reinterpret_cast<glXMakeCurrent_t>(::dlsym(glx_lib_, "glXMakeCurrent"));
    auto fn_swap = reinterpret_cast<glXSwapBuffers_t>(::dlsym(glx_lib_, "glXSwapBuffers"));
    auto fn_destroy = reinterpret_cast<glXDestroyContext_t>(::dlsym(glx_lib_, "glXDestroyContext"));

    if (!fn_choose || !fn_visual || !fn_mc || !fn_swap || !fn_destroy) {
        if (err) *err = "Missing required GLX symbols";
        ::XCloseDisplay(dpy);
        return false;
    }

    int screen = DefaultScreen(dpy);
    const int fb_attrs[] = {
        kGLX_X_RENDERABLE,  1,
        kGLX_DRAWABLE_TYPE, kGLX_WINDOW_BIT,
        kGLX_RENDER_TYPE,   kGLX_RGBA_BIT,
        kGLX_X_VISUAL_TYPE, kGLX_TRUE_COLOR,
        kGLX_RED_SIZE,      8,
        kGLX_GREEN_SIZE,    8,
        kGLX_BLUE_SIZE,     8,
        kGLX_ALPHA_SIZE,    8,
        kGLX_DEPTH_SIZE,    24,
        kGLX_STENCIL_SIZE,  8,
        kGLX_DOUBLEBUFFER,  1,
        0
    };

    int fb_count = 0;
    GLXFBConfigPtr* fbcs = fn_choose(dpy, screen, fb_attrs, &fb_count);
    if (!fbcs || fb_count <= 0) {
        if (err) *err = "glXChooseFBConfig failed";
        ::XCloseDisplay(dpy);
        return false;
    }

    GLXFBConfigPtr fbc = fbcs[0];
    XVisualInfo* vi = fn_visual(dpy, fbc);
    ::XFree(fbcs);
    if (!vi) {
        if (err) *err = "glXGetVisualFromFBConfig failed";
        ::XCloseDisplay(dpy);
        return false;
    }

    Window root = RootWindow(dpy, vi->screen);
    Colormap cmap = ::XCreateColormap(dpy, root, vi->visual, AllocNone);
    XSetWindowAttributes swa{};
    swa.colormap = cmap;
    swa.event_mask = ExposureMask | StructureNotifyMask |
                     KeyPressMask | KeyReleaseMask |
                     ButtonPressMask | ButtonReleaseMask |
                     PointerMotionMask | FocusChangeMask;

    Window win = ::XCreateWindow(dpy, root, 0, 0,
                                 static_cast<unsigned int>(width),
                                 static_cast<unsigned int>(height),
                                 0, vi->depth, InputOutput, vi->visual,
                                 CWColormap | CWEventMask, &swa);
    ::XFree(vi);
    if (!win) {
        if (err) *err = "XCreateWindow failed";
        ::XCloseDisplay(dpy);
        return false;
    }

    ::XStoreName(dpy, win, title.c_str());
    Atom wm_del = ::XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    ::XSetWMProtocols(dpy, win, &wm_del, 1);
    ::XMapWindow(dpy, win);
    ::XFlush(dpy);

    void* ctx = nullptr;
    auto fn_create_attribs = fn_gpa
        ? reinterpret_cast<glXCreateContextAttribsARB_t>(
              fn_gpa(reinterpret_cast<const unsigned char*>("glXCreateContextAttribsARB")))
        : nullptr;
    if (fn_create_attribs) {
        const int ctx_attrs[] = {
            kGLX_CONTEXT_MAJOR_VERSION_ARB, 3,
            kGLX_CONTEXT_MINOR_VERSION_ARB, 3,
            kGLX_CONTEXT_PROFILE_MASK_ARB,  kGLX_CONTEXT_CORE_PROFILE_BIT_ARB,
            0
        };
        ctx = fn_create_attribs(dpy, fbc, nullptr, 1, ctx_attrs);
    }
    if (!ctx && fn_new_ctx) {
        ctx = fn_new_ctx(dpy, fbc, 0x8014 /* GLX_RGBA_TYPE */, nullptr, 1);
    }
    if (!ctx || !fn_mc(dpy, win, ctx)) {
        if (err) *err = "Failed to create or bind GLX context";
        ::XDestroyWindow(dpy, win);
        ::XCloseDisplay(dpy);
        return false;
    }

    if (fn_gpa) {
        auto fn_interval = reinterpret_cast<glXSwapIntervalEXT_t>(
            fn_gpa(reinterpret_cast<const unsigned char*>("glXSwapIntervalEXT")));
        if (fn_interval) fn_interval(dpy, win, 1);
    }

    gl_.viewport = reinterpret_cast<decltype(gl_.viewport)>(resolve_gl_sym(fn_gpa, gl_lib_, "glViewport"));
    gl_.clear_color = reinterpret_cast<decltype(gl_.clear_color)>(resolve_gl_sym(fn_gpa, gl_lib_, "glClearColor"));
    gl_.clear = reinterpret_cast<decltype(gl_.clear)>(resolve_gl_sym(fn_gpa, gl_lib_, "glClear"));
    gl_.gen_textures = reinterpret_cast<decltype(gl_.gen_textures)>(resolve_gl_sym(fn_gpa, gl_lib_, "glGenTextures"));
    gl_.bind_texture = reinterpret_cast<decltype(gl_.bind_texture)>(resolve_gl_sym(fn_gpa, gl_lib_, "glBindTexture"));
    gl_.tex_parameteri = reinterpret_cast<decltype(gl_.tex_parameteri)>(resolve_gl_sym(fn_gpa, gl_lib_, "glTexParameteri"));
    gl_.tex_image_2d = reinterpret_cast<decltype(gl_.tex_image_2d)>(resolve_gl_sym(fn_gpa, gl_lib_, "glTexImage2D"));
    gl_.tex_sub_image_2d = reinterpret_cast<decltype(gl_.tex_sub_image_2d)>(resolve_gl_sym(fn_gpa, gl_lib_, "glTexSubImage2D"));
    gl_.delete_textures = reinterpret_cast<decltype(gl_.delete_textures)>(resolve_gl_sym(fn_gpa, gl_lib_, "glDeleteTextures"));
    gl_.pixel_storei = reinterpret_cast<decltype(gl_.pixel_storei)>(resolve_gl_sym(fn_gpa, gl_lib_, "glPixelStorei"));

    display_ = dpy;
    window_ = win;
    wm_delete_ = wm_del;
    glx_ctx_ = ctx;
    glx_swap_ = reinterpret_cast<decltype(glx_swap_)>(fn_swap);
    glx_destroy_ctx_ = reinterpret_cast<decltype(glx_destroy_ctx_)>(fn_destroy);
    glx_make_current_ = reinterpret_cast<decltype(glx_make_current_)>(fn_mc);
    width_ = width;
    height_ = height;
    should_close_ = false;
    last_time_ = monotonic_sec();
    return true;
}

void X11GlWindow::destroy() {
    if (display_) {
        auto* dpy = static_cast<Display*>(display_);
        if (glx_make_current_) glx_make_current_(dpy, 0, nullptr);
        if (glx_ctx_ && glx_destroy_ctx_) glx_destroy_ctx_(dpy, glx_ctx_);
        if (window_) ::XDestroyWindow(dpy, window_);
        ::XCloseDisplay(dpy);
    }
    display_ = nullptr;
    window_ = 0;
    glx_ctx_ = nullptr;
    if (glx_lib_) {
        ::dlclose(glx_lib_);
        glx_lib_ = nullptr;
    }
    if (gl_lib_) {
        ::dlclose(gl_lib_);
        gl_lib_ = nullptr;
    }
}

bool X11GlWindow::poll_events() {
    if (!display_) return false;
    auto* dpy = static_cast<Display*>(display_);
    ImGuiIO& io = ImGui::GetIO();

    while (::XPending(dpy) > 0) {
        XEvent ev{};
        ::XNextEvent(dpy, &ev);
        switch (ev.type) {
            case ClientMessage:
                if (static_cast<unsigned long>(ev.xclient.data.l[0]) == wm_delete_) {
                    should_close_ = true;
                }
                break;
            case ConfigureNotify:
                width_ = ev.xconfigure.width > 1 ? ev.xconfigure.width : 1;
                height_ = ev.xconfigure.height > 1 ? ev.xconfigure.height : 1;
                break;
            case MotionNotify:
                io.AddMousePosEvent(static_cast<float>(ev.xmotion.x), static_cast<float>(ev.xmotion.y));
                break;
            case ButtonPress:
            case ButtonRelease: {
                bool down = (ev.type == ButtonPress);
                if (ev.xbutton.button == Button1) io.AddMouseButtonEvent(0, down);
                else if (ev.xbutton.button == Button3) io.AddMouseButtonEvent(1, down);
                else if (ev.xbutton.button == Button2) io.AddMouseButtonEvent(2, down);
                else if (down && ev.xbutton.button == Button4) io.AddMouseWheelEvent(0.0f, 1.0f);
                else if (down && ev.xbutton.button == Button5) io.AddMouseWheelEvent(0.0f, -1.0f);
                break;
            }
            case KeyPress:
            case KeyRelease: {
                bool down = (ev.type == KeyPress);
                char buf[32] = {};
                KeySym ks = NoSymbol;
                int len = ::XLookupString(&ev.xkey, buf, sizeof(buf) - 1, &ks, nullptr);
                io.AddKeyEvent(ImGuiMod_Ctrl, (ev.xkey.state & ControlMask) != 0);
                io.AddKeyEvent(ImGuiMod_Shift, (ev.xkey.state & ShiftMask) != 0);
                io.AddKeyEvent(ImGuiMod_Alt, (ev.xkey.state & Mod1Mask) != 0);
                ImGuiKey key = x11_key_to_imgui(ks);
                if (key != ImGuiKey_None) {
                    io.AddKeyEvent(key, down);
                }
                if (down && len > 0 && static_cast<unsigned char>(buf[0]) >= 32 && buf[0] != 127) {
                    buf[len] = '\0';
                    io.AddInputCharactersUTF8(buf);
                }
                break;
            }
            case FocusIn:
                io.AddFocusEvent(true);
                break;
            case FocusOut:
                io.AddFocusEvent(false);
                break;
            default:
                break;
        }
    }

    double now = monotonic_sec();
    float dt = static_cast<float>(now - last_time_);
    last_time_ = now;
    io.DeltaTime = (dt > 0.0f && dt < 0.5f) ? dt : (1.0f / 60.0f);
    io.DisplaySize = ImVec2(static_cast<float>(width_), static_cast<float>(height_));
    return !should_close_;
}

void X11GlWindow::swap_buffers() {
    if (display_ && window_ && glx_swap_) {
        glx_swap_(display_, window_);
    }
}

} // namespace opencast
