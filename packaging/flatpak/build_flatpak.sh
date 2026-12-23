#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VARIANT="${1:-thin}"
VERSION="${OPENCAST_VERSION:-0.1.0}"

if ! command -v flatpak-builder >/dev/null 2>&1; then
    echo "ERROR: flatpak-builder not installed. Run on a host/CI runner with flatpak-builder and org.freedesktop.Sdk//24.08." >&2
    exit 1
fi

if [ "$VARIANT" = "cuda" ]; then
    MANIFEST="$ROOT_DIR/packaging/flatpak/io.github.opencast.OpenCast.cuda.yml"
    BUNDLE="$ROOT_DIR/dist/flatpak/OpenCast-${VERSION}-cuda-x86_64.flatpak"
else
    MANIFEST="$ROOT_DIR/packaging/flatpak/io.github.opencast.OpenCast.yml"
    BUNDLE="$ROOT_DIR/dist/flatpak/OpenCast-${VERSION}-x86_64.flatpak"
fi

mkdir -p "$ROOT_DIR/dist/flatpak" "$ROOT_DIR/flatpak-repo"
flatpak-builder --force-clean --repo="$ROOT_DIR/flatpak-repo" "$ROOT_DIR/flatpak-build-${VARIANT}" "$MANIFEST"
flatpak build-bundle "$ROOT_DIR/flatpak-repo" "$BUNDLE" io.github.opencast.OpenCast
ls -lh "$BUNDLE"
