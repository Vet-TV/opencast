#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VARIANT="${1:-cuda}"
VERSION="${OPENCAST_VERSION:-0.1.0}"

if ! command -v snapcraft >/dev/null 2>&1; then
    echo "ERROR: snapcraft not installed. Build on Ubuntu with snapcraft/LXD or via GitHub Actions release-packages.yml." >&2
    exit 1
fi

trap 'rm -rf "$ROOT_DIR/snap"' EXIT
mkdir -p "$ROOT_DIR/snap" "$ROOT_DIR/dist/snap"
cp "$ROOT_DIR/packaging/snap/snapcraft.yaml" "$ROOT_DIR/snap/snapcraft.yaml"
if [ "$VARIANT" = "thin" ]; then
    sed -i 's/-DOPENCAST_VARIANT=cuda/-DOPENCAST_VARIANT=thin/' "$ROOT_DIR/snap/snapcraft.yaml"
    sed -i 's|lib-cuda|lib-cpu|g' "$ROOT_DIR/snap/snapcraft.yaml"
    OUT_SNAP="$ROOT_DIR/dist/snap/opencast_${VERSION}_amd64.snap"
else
    OUT_SNAP="$ROOT_DIR/dist/snap/opencast-cuda_${VERSION}_amd64.snap"
fi

rm -f "$ROOT_DIR"/*.snap "$OUT_SNAP"
(cd "$ROOT_DIR" && snapcraft pack --destructive-mode)
BUILT_SNAP="$(find "$ROOT_DIR" -maxdepth 1 -name '*.snap' | head -n 1)"
if [ -z "$BUILT_SNAP" ]; then
    echo "ERROR: snapcraft completed without producing a .snap file." >&2
    exit 1
fi
mv "$BUILT_SNAP" "$OUT_SNAP"
ls -lh "$OUT_SNAP"
