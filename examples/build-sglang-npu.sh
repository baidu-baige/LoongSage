#!/usr/bin/env bash
# Build the Ascend 910B2C SGLang base image from upstream npu.Dockerfile + 910B patch.
# Usage: examples/build-sglang-npu.sh [--prepare-only]; env: SGLANG_TAG, IMAGE_TAG.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SGLANG_TAG="${SGLANG_TAG:-v1.0.0}"
CANN_VERSION=9.1.0
DEVICE_TYPE=910b
TARGETARCH="${TARGETARCH:-$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')}"
IMAGE_TAG="${IMAGE_TAG:-loongsage/sglang:${SGLANG_TAG}-cann${CANN_VERSION}-a2-amd64}"

workdir="$(mktemp -d)"
trap 'rm -rf "${workdir}"' EXIT

echo ">>> Fetching sglang ${SGLANG_TAG} docker/npu.Dockerfile"
curl -fsSL --retry 3 --retry-delay 2 \
    "https://raw.githubusercontent.com/sgl-project/sglang/${SGLANG_TAG}/docker/npu.Dockerfile" \
    -o "${workdir}/npu.Dockerfile"

echo ">>> Applying 910B patch"
patch -p1 --batch --forward -d "${workdir}" < "${SCRIPT_DIR}/../docker/patch/sglang-v1.0.0-npu-910b.patch"

if [[ "${1:-}" == "--prepare-only" ]]; then
    echo ">>> Prepared: ${workdir}/npu.Dockerfile"
    trap - EXIT
    exit 0
fi

args=(
    --build-arg "DEVICE_TYPE=${DEVICE_TYPE}"
    --build-arg "SGLANG_TAG=${SGLANG_TAG}"
    --build-arg "TARGETARCH=${TARGETARCH}"
)

echo ">>> Building ${IMAGE_TAG}"
docker build "${args[@]}" -t "${IMAGE_TAG}" -f "${workdir}/npu.Dockerfile" "${workdir}"
