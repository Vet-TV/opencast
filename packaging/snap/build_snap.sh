#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VARIANT="${1:-cuda}"

if ! command -v snapcraft >/dev/null 2>&1; then
    echo "ERROR: snapcraft not installed. Build on Ubuntu with snapcraft/LXD or via GitHub Actions release-packages.yml." >&2
    exit 1
fi

mkdir -p "$ROOT_DIR/snap" "$ROOT_DIR/dist/snap"
cp "$ROOT_DIR/packaging/snap/snapcraft.yaml" "$ROOT_DIR/snap/snapcraft.yaml"
if [ "$VARIANT" = "thin" ]; then
    sed -i 's/-DOPENCAST_VARIANT=cuda/-DOPENCAST_VARIANT=thin/' "$ROOT_DIR/snap/snapcraft.yaml"
    sed -i 's|lib-cuda|lib-cpu|g' "$ROOT_DIR/snap/snapcraft.yaml"
fi

(cd "$ROOT_DIR" && snapcraft pack --destructive-mode)
mv "$ROOT_DIR"/*.snap "$ROOT_DIR/dist/snap/" 2>/dev/null || true
ls -lh "$ROOT_DIR/dist/snap/"
