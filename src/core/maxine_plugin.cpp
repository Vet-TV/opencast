#include "core/maxine_plugin.hpp"

#include <dlfcn.h>
#include <filesystem>
#include <vector>

namespace opencast {

namespace {
std::filesystem::path find_lib_recursive(const std::filesystem::path& root, const std::string& name) {
    std::error_code ec;
    if (!std::filesystem::is_directory(root, ec)) return {};
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
             root, std::filesystem::directory_options::skip_permission_denied, ec)) {
        if (entry.is_regular_file(ec) && entry.path().filename() == name) {
            return entry.path();
        }
    }
    return {};
}
} // namespace

MaxineStatus probe_maxine_sdk(const std::string& sdk_dir) {
    MaxineStatus st;
    if (sdk_dir.empty()) {
        st.detail = "Not configured (optional BYO NGC Maxine Linux SDK path)";
        return st;
    }
    st.configured = true;
    std::filesystem::path root(sdk_dir);
    std::error_code ec;
    if (!std::filesystem::is_directory(root, ec)) {
        st.detail = "Directory does not exist: " + sdk_dir;
        return st;
    }

    auto afx = find_lib_recursive(root, "libnv_audiofx.so");
    auto vfx = find_lib_recursive(root, "libVideoFX.so");

    if (!afx.empty()) {
        st.afx_found = true;
        st.afx_path = afx.string();
        void* h = ::dlopen(afx.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            st.afx_loadable = true;
            ::dlclose(h);
        }
    }
    if (!vfx.empty()) {
        st.vfx_found = true;
        st.vfx_path = vfx.string();
        void* h = ::dlopen(vfx.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            st.vfx_loadable = true;
            ::dlclose(h);
        }
    }

    if (st.afx_loadable || st.vfx_loadable) {
        st.detail = "Detected loadable Maxine SDK libraries (BYO-SDK mode ready)";
    } else if (st.afx_found || st.vfx_found) {
        st.detail = "Found Maxine .so files, but dependencies/CUDA driver failed to load";
    } else {
        st.detail = "No libnv_audiofx.so or libVideoFX.so found under " + sdk_dir;
    }
    return st;
}

} // namespace opencast
