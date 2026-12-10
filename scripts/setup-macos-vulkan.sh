#!/bin/bash
# Opt-in extraction of pinned Homebrew macOS 27 (Golden Gate) arm64 bottles.
# No brew install, sudo, shell configuration changes, or normal-build download.
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: scripts/setup-macos-vulkan.sh [--with-headers]' \
        'Extract Vulkan Loader and MoltenVK into this checkout’s target/.local-vk.' \
        'Only macOS 27 arm64 is supported. --with-headers adds C probe headers.'
}

with_headers=0
case ${1-} in
    '') ;;
    --with-headers) with_headers=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    usage >&2
    exit 2
fi

if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    printf '%s\n' 'Expected macOS with a native arm64 process.' >&2
    exit 1
fi
os_version=$(sw_vers -productVersion)
case $os_version in
    27|27.*) ;;
    *) printf 'No tested bottle set for macOS %s; expected macOS 27 (Golden Gate).\n' "$os_version" >&2; exit 1 ;;
esac

repo=$(cd -P -- "$(dirname -- "$0")/.." && pwd -P)
root="$repo/target/.local-vk"
downloads="$root/downloads"
for path in "$repo/target" "$root" "$downloads"; do
    if [[ -L $path ]]; then
        printf 'Refusing to write through a symlink: %s\n' "$path" >&2
        exit 1
    fi
done
mkdir -p -- "$downloads"

extract_bottle() {
    local formula=$1 version=$2 digest=$3 archive
    archive="$downloads/$formula-$version.tar.gz"
    if [[ -L $archive ]]; then
        printf 'Refusing to write through a symlink: %s\n' "$archive" >&2
        return 1
    fi
    if [[ ! -f $archive ]] || ! printf '%s  %s\n' "$digest" "$archive" | shasum -a 256 -c --status; then
        curl --proto '=https' --tlsv1.2 --fail --silent --show-error --location \
            --connect-timeout 15 --max-time 180 --header 'Authorization: Bearer QQ==' \
            --output "$archive" \
            "https://ghcr.io/v2/homebrew/core/$formula/blobs/sha256:$digest"
    fi
    printf '%s  %s\n' "$digest" "$archive" | shasum -a 256 -c
    tar -xf "$archive" -C "$root"
}

# https://formulae.brew.sh/api/formula/vulkan-loader.json (arm64_golden_gate)
extract_bottle vulkan-loader 1.4.363.0 65ddf6c37607565edcc225cb6b0e7ae3d46b3b0f55e961d35edfad322e72e4bf
# https://formulae.brew.sh/api/formula/molten-vk.json (arm64_golden_gate)
extract_bottle molten-vk 1.4.2 0de19dbda466d4dabcfdd57963f81764e6f33447b723623683a0a3ddde954031
if (( with_headers )); then
    # https://formulae.brew.sh/api/formula/vulkan-headers.json (all)
    extract_bottle vulkan-headers 1.4.363.0 64cb4ed61848cac6cbe070562d383f6d50a402524dee42f2a19ec0546736fe10
fi

loader="$root/vulkan-loader/1.4.363.0/lib"
icd="$root/molten-vk/1.4.2/etc/vulkan/icd.d/MoltenVK_icd.json"
test -f "$loader/libvulkan.dylib"
test -f "$icd"
printf 'Vulkan runtime extracted. Run an already-built binary with:\n'
printf '  DYLD_LIBRARY_PATH=%q VK_DRIVER_FILES=%q /path/to/binary\n' "$loader" "$icd"
