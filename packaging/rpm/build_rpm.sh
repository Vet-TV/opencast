#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VARIANT="${1:-thin}"   # thin | cuda
VERSION="${OPENCAST_VERSION:-0.1.0}"

if [[ "$VARIANT" != "thin" && "$VARIANT" != "cuda" ]]; then
    echo "Usage: $0 [thin|cuda]" >&2
    exit 1
fi

mkdir -p "$ROOT_DIR/dist/rpm"
RPM_FLAG="--without cuda"
[ "$VARIANT" = "cuda" ] && RPM_FLAG="--with cuda"

if command -v rpmbuild >/dev/null 2>&1; then
    RPMTOP="$(mktemp -d "${TMPDIR:-/tmp}/opencast-rpm.XXXXXX")"
    trap 'rm -rf "$RPMTOP"' EXIT
    mkdir -p "$RPMTOP"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}
    tar -czf "$RPMTOP/SOURCES/opencast-${VERSION}.tar.gz" \
        --transform "s,^,opencast-${VERSION}/," \
        -C "$ROOT_DIR" CMakeLists.txt LICENSE NOTICE THIRD_PARTY_NOTICES.md src data scripts third_party
    cp "$ROOT_DIR/packaging/rpm/opencast.spec" "$RPMTOP/SPECS/"
    rpmbuild --define "_topdir $RPMTOP" $RPM_FLAG -bb "$RPMTOP/SPECS/opencast.spec"
    find "$RPMTOP/RPMS" -name '*.rpm' -exec cp -a {} "$ROOT_DIR/dist/rpm/" \;
    ls -lh "$ROOT_DIR/dist/rpm/"
elif command -v docker >/dev/null 2>&1; then
    echo "[rpm] rpmbuild not installed; attempting build inside Fedora container..."
    docker run --rm -v "$ROOT_DIR:/src" fedora:41 bash -c "
        dnf install -y rpm-build cmake gcc-c++ openssl-devel libX11-devel tar gzip &&
        mkdir -p /tmp/rpm/{BUILD,RPMS,SOURCES,SPECS,SRPMS} &&
        tar -czf /tmp/rpm/SOURCES/opencast-${VERSION}.tar.gz --transform 's,^,opencast-${VERSION}/,' -C /src CMakeLists.txt LICENSE NOTICE THIRD_PARTY_NOTICES.md src data scripts third_party &&
        cp /src/packaging/rpm/opencast.spec /tmp/rpm/SPECS/ &&
        rpmbuild --define '_topdir /tmp/rpm' $RPM_FLAG -bb /tmp/rpm/SPECS/opencast.spec &&
        cp -a /tmp/rpm/RPMS/*/*.rpm /src/dist/rpm/
    "
else
    echo "ERROR: Neither rpmbuild nor docker is available." >&2
    exit 1
fi
