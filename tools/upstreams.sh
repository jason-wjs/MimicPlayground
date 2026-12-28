#!/usr/bin/env bash
# Fetch only the requested upstreams. Verify revisions before adding missing G1 meshes.
set -euo pipefail
cd "$(dirname "$0")/.."
fetch_pinned() {
    local name=$1 owner=$2 rev=$3 dest=external/$1
    shift 3
    if [[ ! -e $dest ]]; then
        git init -q "$dest"
        git -C "$dest" remote add origin "https://github.com/$owner/$name.git"
        git -C "$dest" config remote.origin.promisor true
        git -C "$dest" config remote.origin.partialclonefilter blob:none
        git -C "$dest" fetch --depth=1 --filter=blob:none origin "$rev"
        git -C "$dest" sparse-checkout set "$@"
        git -C "$dest" checkout -q --detach "$rev"
    fi
    if [[ $(git -C "$dest" rev-parse HEAD) != "$rev" ]]; then
        echo "Wrong revision in $dest, expected $rev" >&2
        exit 1
    fi
    echo "$name $rev"
}

fetch_pinned MimicNow wangyenjen 5b88138e0ceebb16f29b692da0d216090c216c86 tools configs scripts mimicnow data/g1_description data/g1_usd
if [[ ${1:-} == nabla || ${1:-} == all-with-nabla ]]; then
    fetch_pinned NablaMimic sailab-ai bfbb2a6773b4776c17402a34a93ec7589d9c7c18 src scripts configs patches
fi
if [[ ${1:-} == all || ${1:-} == all-with-nabla ]]; then
    fetch_pinned xmimic nico-bohlinger 63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb tools docs xmimic native assets/g1
    fetch_pinned PartyMimic Roboparty 8ee98945a36b4c4bd4288ba686989ec2029b3112 src tools scripts
    # The pinned G1 meshes match XMimic byte-for-byte. No LAFAN download is needed.
    (
        cd external/xmimic
        mkdir -p assets/g1/assets/meshes
        while read -r digest file; do
            [[ $file == assets/g1/assets/meshes/*.STL ]] || continue
            if [[ ! -e $file ]]; then
                cp "../MimicNow/data/g1_description/meshes/${file##*/}" "$file"
            fi
            printf '%s  %s\n' "$digest" "$file" | sha256sum --check --quiet
        done < tools/data_sha256.txt
    )
fi
