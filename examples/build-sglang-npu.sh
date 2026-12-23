#!/usr/bin/env bash
# Build the Ascend 910B2C SGLang base image from upstream npu.Dockerfile + 910B patch.
# Usage: examples/build-sglang-npu.sh [--prepare-only]; env: SGLANG_TAG, IMAGE_TAG.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SGLANG_TAG="${SGLANG_TAG:-v1.0.0}"
DEVICE_TYPE=910b
TARGETARCH="${TARGETARCH:-$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')}"
PATCH_FILE="${SCRIPT_DIR}/../docker/patch/sglang-${SGLANG_TAG}-npu-${DEVICE_TYPE}.patch"

workdir="$(mktemp -d)"
trap 'rm -rf "${workdir}"' EXIT

echo ">>> Fetching sglang ${SGLANG_TAG} docker/npu.Dockerfile"
curl -fsSL --retry 3 --retry-delay 2 \
    "https://raw.githubusercontent.com/sgl-project/sglang/${SGLANG_TAG}/docker/npu.Dockerfile" \
    -o "${workdir}/npu.Dockerfile"

echo ">>> Applying ${PATCH_FILE##*/}"
patch -p1 --batch --forward -d "${workdir}" < "${PATCH_FILE}"

if [[ "${1:-}" == "--prepare-only" ]]; then
    echo ">>> Prepared: ${workdir}/npu.Dockerfile"
    trap - EXIT
    exit 0
fi

CANN_VERSION="$(sed -n 's/^ARG CANN_VERSION=//p' "${workdir}/npu.Dockerfile")"
IMAGE_TAG="${IMAGE_TAG:-loongsage/sglang:${SGLANG_TAG}-cann${CANN_VERSION}-a2-${TARGETARCH}}"

args=(
    --build-arg "DEVICE_TYPE=${DEVICE_TYPE}"
    --build-arg "SGLANG_TAG=${SGLANG_TAG}"
    --build-arg "TARGETARCH=${TARGETARCH}"
)

echo ">>> Building ${IMAGE_TAG}"
docker build "${args[@]}" -t "${IMAGE_TAG}" -f "${workdir}/npu.Dockerfile" "${workdir}"
