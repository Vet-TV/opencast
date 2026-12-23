#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FORMATS="appimage,deb"
VARIANT="both"
export BUNDLE_CUDA_REDIST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --format) FORMATS="$2"; shift 2 ;;
        --variant) VARIANT="$2"; shift 2 ;;
        --bundle-cuda-redist) BUNDLE_CUDA_REDIST=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--format appimage,deb,rpm,flatpak,snap|all] [--variant thin|cuda|both] [--bundle-cuda-redist]"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [ "$FORMATS" = "all" ]; then
    FORMATS="appimage,deb,rpm,flatpak,snap"
fi

case "$VARIANT" in
    thin) VARIANTS=(thin) ;;
    cuda) VARIANTS=(cuda) ;;
    both) VARIANTS=(thin cuda) ;;
    *) echo "Invalid --variant: $VARIANT" >&2; exit 1 ;;
esac

IFS=',' read -r -a FMT_LIST <<< "$FORMATS"
for fmt in "${FMT_LIST[@]}"; do
    for var in "${VARIANTS[@]}"; do
        echo "=== Building format=$fmt variant=$var ==="
        case "$fmt" in
            appimage) bash "$ROOT_DIR/packaging/appimage/build_appimage.sh" "$var" ;;
            deb)      bash "$ROOT_DIR/packaging/debian/build_deb.sh" "$var" ;;
            rpm)      bash "$ROOT_DIR/packaging/rpm/build_rpm.sh" "$var" ;;
            flatpak)  bash "$ROOT_DIR/packaging/flatpak/build_flatpak.sh" "$var" ;;
            snap)     bash "$ROOT_DIR/packaging/snap/build_snap.sh" "$var" ;;
            *) echo "Unknown format: $fmt" >&2; exit 1 ;;
        esac
    done
done

if [ -d "$ROOT_DIR/dist" ]; then
    (cd "$ROOT_DIR/dist" && find . -type f \( -name '*.AppImage' -o -name '*.deb' -o -name '*.rpm' -o -name '*.flatpak' -o -name '*.snap' \) | sort | xargs -r sha256sum > SHA256SUMS)
    echo "=== Generated dist/SHA256SUMS ==="
    cat "$ROOT_DIR/dist/SHA256SUMS"
fi
