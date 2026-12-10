#!/bin/sh
# Use this as Cargo's target runner, or pass an already-built executable.
# Set the loader path here (after Cargo/macOS have launched this shell), not in
# the parent of `cargo run`. No SDK download, sudo or system-wide configuration.
set -eu
if [ "$#" -eq 0 ]; then
    printf '用法：%s <可执行文件> [参数...]\n' "$0" >&2
    exit 2
fi
if [ "$(uname -s)" = Darwin ]; then
    root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
    sdk="$root/target/.local-vk"
    loader=${ISLEWARD_VK_LOADER_DIR:-"$sdk/vulkan-loader/1.4.363.0/lib"}
    icd=${ISLEWARD_VK_ICD:-${VK_DRIVER_FILES:-"$sdk/molten-vk/1.4.2/etc/vulkan/icd.d/MoltenVK_icd.json"}}
    if [ ! -r "$loader/libvulkan.dylib" ] || [ ! -r "$icd" ]; then
        printf '%s\n' '缺少 Vulkan loader 或 ICD；请先运行 setup-macos-vulkan.sh，或指定 ISLEWARD_VK_LOADER_DIR 和 ISLEWARD_VK_ICD。' >&2
        exit 2
    fi
    export DYLD_LIBRARY_PATH="$loader${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
    export VK_DRIVER_FILES="$icd"
fi
export BOOTSTARP_GPU_BACKEND=vulkan
exec "$@"
