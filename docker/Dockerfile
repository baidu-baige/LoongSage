FROM lmsysorg/sglang:v1.0.0

WORKDIR /sgl-workspace

# env
ARG PIP_NO_CACHE_DIR=1
RUN pip config set global.break-system-packages true

# compile
RUN MAX_JOBS=128 pip install -v --no-build-isolation --config-settings "--build-option=--cpp_ext" --config-settings "--build-option=--cuda_ext" git+https://github.com/NVIDIA/apex.git
RUN MAX_JOBS=128 pip install --no-build-isolation causal-conv1d==1.6.1
RUN MAX_JOBS=128 NVTE_FRAMEWORK=pytorch NVTE_BUILD_THREADS_PER_JOB=4 pip install -v --no-build-isolation git+https://github.com/NVIDIA/TransformerEngine.git@v2.16
RUN MAX_JOBS=16 pip install -v --no-build-isolation "flash-attn-3 @ git+https://github.com/Dao-AILab/flash-attention@main#subdirectory=hopper"

# pip only
RUN pip install ray[default]==2.55.1 hydra-core==1.3.8
RUN pip install mlflow-skinny==3.16.0 wandb==0.28.0
RUN pip install nvidia-resiliency-ext==0.6.0
RUN pip install "flash-attn-4[cu13]==4.0.0b42"
RUN pip install transformers==5.23.0

# for dsv4
RUN pip install --no-build-isolation git+https://github.com/Dao-AILab/fast-hadamard-transform.git@v1.1.0.post2
# for qwen3.8
RUN pip install flash-linear-attention==0.5.2
# for qwen-vl
RUN pip install qwen-vl-utils==0.0.14

RUN pip install mini-swe-agent==2.4.5 litellm==1.80.0
RUN ARCH="$(uname -m)" && case "$ARCH" in \
      x86_64)  ARCH=amd64 ;; \
      aarch64) ARCH=arm64 ;; \
      *) echo "unsupported arch: $ARCH" && exit 1 ;; \
    esac && \
    curl -fsSLO "https://dl.k8s.io/release/v1.28.0/bin/linux/${ARCH}/kubectl" && \
    chmod +x kubectl && mv kubectl /usr/local/bin/kubectl

# git
RUN git clone https://github.com/NVIDIA-NeMo/Megatron-Bridge.git && cd Megatron-Bridge && git checkout 17530a274 && pip install --no-deps --no-build-isolation -e .
RUN git clone https://github.com/NVIDIA/Megatron-LM.git && cd Megatron-LM && git checkout 2ab6361e4 && pip install --no-deps --no-build-isolation -e .

# sglang main b7b58a5153 + upstream qwen4 branch (Qwen4 day-0, 1aa4540dc6).
# 4d86ea2ea5 is on main only (after b7b58a5153): without it
# release_memory_occupation(tags=["kv_cache"]) writes into unmapped PLE state
# pools and fails with CUDA error 700 on the colocated offload path.
RUN rm -rf sglang && git clone https://github.com/sgl-project/sglang.git && cd sglang && git checkout b7b58a5153 \
    && git -c user.name=loongsage -c user.email=loongsage@localhost merge --no-ff --no-edit 1aa4540dc6 \
    && git -c user.name=loongsage -c user.email=loongsage@localhost cherry-pick 4d86ea2ea5 \
    && cd python && pip install --no-deps --no-build-isolation -e .

# deps the merged sglang tree pins above the v1.0.0 image (sglang is installed with --no-deps)
RUN pip install sgl-deep-ep==0.1.3 tml-renderers==0.4.2 xgrammar==0.2.9

# loongsage
# NOTE: the pinned commit must contain docker/patch/sglang-b7b58a5153.patch,
# docker/patch/qwen4/megatron-bridge.patch and conf/qwen4_35b_a3b/.
RUN git clone https://github.com/baidu-baige/LoongSage.git && cd LoongSage && git checkout 96950c6 && pip install --no-deps --no-build-isolation -e .
#RUN git clone https://github.com/sallon88/LoongSage.git && cd LoongSage && git checkout 69b4e59 && pip install --no-deps --no-build-isolation -e .

# patch
RUN cd /sgl-workspace/sglang && git apply ../LoongSage/docker/patch/sglang-b7b58a5153.patch
RUN cd /sgl-workspace/Megatron-LM && git apply ../LoongSage/docker/patch/dsv41/megatron-core.patch
RUN cd /sgl-workspace/Megatron-Bridge && git apply ../LoongSage/docker/patch/dsv41/megatron-bridge.patch
RUN cd /sgl-workspace/Megatron-Bridge && git apply ../LoongSage/docker/patch/inkling2/megatron-bridge.patch
# Qwen4 release checkpoints declare qwen4_moe; Transformers only registers qwen4_exp
RUN cd /sgl-workspace/Megatron-Bridge && git apply ../LoongSage/docker/patch/qwen4/megatron-bridge.patch
