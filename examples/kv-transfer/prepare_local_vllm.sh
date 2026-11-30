#!/usr/bin/env bash
# Pack the files of a local vLLM checkout that differ from an upstream commit
# into an archive, the build context Dockerfile.h6 lays over that commit's
# precompiled install. The vllm/ Python files go over the install, and tests/
# comes along. The branch changes Python only (no csrc), so the precompiled
# kernels still match.
#
#   examples/kv-transfer/prepare_local_vllm.sh /path/to/vllm base-sha archive-name
#
# For H6 (see h6.yaml): the peer-stage checkout, the upstream commit it last
# merged, and local_vllm_peer_stage.tar.gz.
#
# The base must equal the `sources.VLLM.ref` of the experiment files and the
# VLLM_SHA build arg; the Dockerfile fails the build otherwise.
set -euo pipefail
SRC="${1:?usage: prepare_local_vllm.sh /path/to/vllm base-sha archive-name}"
# The merge base the image installs (VLLM_SHA in the experiment files).
BASE="${2:?base sha}"
ARCHIVE="${3:?archive name}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/local_vllm"

rm -rf "$OUT"
mkdir -p "$OUT/vllm" "$OUT/tests"
# Files in the working tree that differ from the base (minus deletions), plus new
# untracked ones.
{
    git -C "$SRC" diff --name-only --diff-filter=d "$BASE" -- vllm
    git -C "$SRC" ls-files --others --exclude-standard -- vllm
} | sort -u | while read -r f; do
    mkdir -p "$OUT/$(dirname "$f")"
    cp "$SRC/$f" "$OUT/$f"
done
if git -C "$SRC" diff --name-only "$BASE" -- csrc CMakeLists.txt cmake requirements pyproject.toml | grep -q .; then
    echo "WARNING: the checkout changes csrc/CMake/requirements vs $BASE; the precompiled wheel or its deps may not match" >&2
fi
rsync -a --exclude '__pycache__' "$SRC/tests/" "$OUT/tests/"
echo "base:     $(git -C "$SRC" rev-parse "$BASE")"
echo "head:     $(git -C "$SRC" rev-parse HEAD)"
echo "overlay:  $(find "$OUT/vllm" -type f | wc -l) vllm files"
git -C "$SRC" rev-parse "$BASE" > "$OUT/BASE_SHA"
git -C "$SRC" rev-parse HEAD > "$OUT/HEAD_SHA"
# One archive instead of ~3000 small files: Modal uploads the build context file
# by file, and the tests/ tree alone took over an hour.
COPYFILE_DISABLE=1 tar --no-xattrs -C "$OUT" -czf "$HERE/$ARCHIVE" vllm tests BASE_SHA HEAD_SHA
rm -rf "$OUT"
echo "archive:  $(du -h "$HERE/$ARCHIVE" | cut -f1) $ARCHIVE"
