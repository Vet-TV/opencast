%bcond_with cuda
%{!?_userunitdir:%define _userunitdir %{_prefix}/lib/systemd/user}
%global debug_package %{nil}
%global __brp_check_rpaths %{nil}
%global __provides_exclude_from ^%{_libdir}/opencast/.*\.so.*$
%global __requires_exclude ^(libonnxruntime|libcublas|libcudart|libcudnn|libcufft|libcurand|libnvrtc|libnvJitLink|libnvinfer|libnvonnxparser|libcuda).*$

%if %{with cuda}
Name:           opencast-cuda
Conflicts:      opencast
%define ort_subdir lib-cuda
%define build_variant cuda
%else
Name:           opencast
Conflicts:      opencast-cuda
%define ort_subdir lib-cpu
%define build_variant thin
%endif

Version:        0.1.0
Release:        1%{?dist}
Summary:        OpenCast - Native AI Audio & Camera Broadcast Studio for Linux
License:        Apache-2.0
URL:            https://github.com/Vet-TV/opencast
Source0:        opencast-%{version}.tar.gz

BuildRequires:  cmake >= 3.20
BuildRequires:  gcc-c++
BuildRequires:  openssl-devel
BuildRequires:  libX11-devel

Requires:       openssl-libs
Requires:       libX11
Requires:       mesa-libGL
Requires:       pulseaudio-libs
Recommends:     v4l2loopback
Recommends:     v4l-utils
Recommends:     pipewire-utils

%description
OpenCast is a clean-room native C++20 AI audio and camera broadcast studio
for Linux. Provides DeepFilterNet3 speech noise removal, virtual audio devices,
IS-Net/BiRefNet/optional RVM background matting, YuNet auto-framing, adaptive
face relighting, video enhancement, and v4l2loopback virtual camera output.

%prep
%autosetup -n opencast-%{version}

%build
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DOPENCAST_VARIANT=%{build_variant} \
    -DOPENCAST_BUILD_TESTS=OFF
cmake --build build -j%{?_smp_build_ncpus}

%install
install -d %{buildroot}%{_bindir}
install -d %{buildroot}%{_libdir}/opencast
install -d %{buildroot}%{_userunitdir}
install -d %{buildroot}%{_datadir}/applications
install -d %{buildroot}%{_datadir}/metainfo
install -d %{buildroot}%{_datadir}/icons/hicolor/scalable/apps
install -d %{buildroot}%{_datadir}/icons/hicolor/256x256/apps
install -d %{buildroot}%{_datadir}/opencast/scripts
install -d %{buildroot}/etc/modprobe.d
install -d %{buildroot}/etc/modules-load.d

install -m 755 build/opencast %{buildroot}%{_libdir}/opencast/opencast
cp -a third_party/onnxruntime/%{ort_subdir}/libonnxruntime*.so* %{buildroot}%{_libdir}/opencast/
%if %{with cuda}
if [ -d third_party/cuda-redist ]; then
    install -d %{buildroot}%{_libdir}/opencast/cuda
    find third_party/cuda-redist -maxdepth 2 -name '*.so*' \
        ! -name 'libcuda.so*' ! -name 'libnvidia-*' ! -name 'libGL*.so*' \
        -exec cp -a {} %{buildroot}%{_libdir}/opencast/cuda/ \;
fi
%endif

cat > %{buildroot}%{_bindir}/opencast << 'EOF'
#!/usr/bin/env bash
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
EXTRA=""
for d in "$DATA_HOME/opencast/runtime/cuda/lib/cuda" "$DATA_HOME/opencast/runtime/cuda/lib" "%{_libdir}/opencast/cuda" "%{_libdir}/opencast"; do
    [ -d "$d" ] && EXTRA="${EXTRA:+$EXTRA:}$d"
done
export LD_LIBRARY_PATH="${EXTRA}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec %{_libdir}/opencast/opencast "$@"
EOF
chmod 755 %{buildroot}%{_bindir}/opencast

cat > %{buildroot}%{_userunitdir}/opencast.service << 'EOF'
[Unit]
Description=OpenCast AI Audio & Camera Studio Daemon
After=graphical-session.target pipewire.service

[Service]
Type=simple
ExecStart=/usr/bin/opencast --daemon
Restart=on-failure
RestartSec=3

[Install]
WantedBy=graphical-session.target
EOF

install -m 644 data/io.github.opencast.OpenCast.desktop %{buildroot}%{_datadir}/applications/
install -m 644 data/io.github.opencast.OpenCast.metainfo.xml %{buildroot}%{_datadir}/metainfo/
install -m 644 data/icons/io.github.opencast.OpenCast.svg %{buildroot}%{_datadir}/icons/hicolor/scalable/apps/
install -m 644 data/icons/io.github.opencast.OpenCast.png %{buildroot}%{_datadir}/icons/hicolor/256x256/apps/
install -m 755 data/scripts/setup_v4l2loopback.sh %{buildroot}%{_datadir}/opencast/scripts/
install -m 755 scripts/stage_cuda_redist.py %{buildroot}%{_datadir}/opencast/scripts/

echo 'options v4l2loopback devices=1 video_nr=10 card_label="OpenCast Camera" exclusive_caps=1 max_buffers=4' \
    > %{buildroot}/etc/modprobe.d/opencast-v4l2loopback.conf
echo 'v4l2loopback' > %{buildroot}/etc/modules-load.d/opencast-v4l2loopback.conf

%post
modprobe v4l2loopback devices=1 video_nr=10 card_label="OpenCast Camera" exclusive_caps=1 max_buffers=4 2>/dev/null || true

%files
%license LICENSE NOTICE THIRD_PARTY_NOTICES.md
%{_bindir}/opencast
%{_libdir}/opencast/
%{_userunitdir}/opencast.service
%{_datadir}/applications/io.github.opencast.OpenCast.desktop
%{_datadir}/metainfo/io.github.opencast.OpenCast.metainfo.xml
%{_datadir}/icons/hicolor/scalable/apps/io.github.opencast.OpenCast.svg
%{_datadir}/icons/hicolor/256x256/apps/io.github.opencast.OpenCast.png
%{_datadir}/opencast/scripts/setup_v4l2loopback.sh
%{_datadir}/opencast/scripts/stage_cuda_redist.py
%config(noreplace) /etc/modprobe.d/opencast-v4l2loopback.conf
%config(noreplace) /etc/modules-load.d/opencast-v4l2loopback.conf

%changelog
* Tue Dec 22 2026 OpenCast Contributors <opencast@example.org> - 0.1.0-1
- Initial OpenCast dual-variant release (thin and cuda).
