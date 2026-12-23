#pragma once

#include <string>

namespace opencast {

struct MaxineStatus {
    bool configured = false;
    bool afx_found = false;
    bool vfx_found = false;
    bool afx_loadable = false;
    bool vfx_loadable = false;
    std::string afx_path;
    std::string vfx_path;
    std::string detail;
};

// Probes a user-provided NVIDIA Maxine Linux SDK directory (BYO-SDK only).
// OpenCast never bundles or redistributes proprietary Maxine binaries/models.
MaxineStatus probe_maxine_sdk(const std::string& sdk_dir);

} // namespace opencast
