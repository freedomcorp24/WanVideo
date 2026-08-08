FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip git && \
    rm -rf /var/lib/apt/lists/*

# torch FIRST, from the cu124 index, so nothing below can drag in a cu12x wheel
# that disagrees with the base image.
RUN pip3 install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cu124

# diffusers is PINNED here, unlike the image workers.
#   - Wan 2.2 needs >= 0.35.0. 0.34.0 does not contain transformer_2 /
#     boundary_ratio / guidance_scale_2 at all, so it silently cannot load an
#     A14B MoE repo.
#   - It is pinned rather than floating because diffusers 0.39 declares
#     torch>=2.6 and it is NOT confirmed that cu124 wheels exist above torch
#     2.6. A floating install months from now can therefore pull a diffusers
#     that wants a torch this base image cannot provide.
# peft        - required by load_lora_weights(); without it the LoRA calls raise
# imageio +
# imageio-ffmpeg - required by diffusers.utils.export_to_video. NEITHER is a
#              diffusers dependency. Without imageio it silently falls back to a
#              deprecated OpenCV writer; without imageio-ffmpeg it raises.
# ftfy        - used by Wan's prompt cleanup path (is_ftfy_available)
RUN pip3 install --no-cache-dir \
    "diffusers==0.36.0" transformers accelerate safetensors sentencepiece protobuf \
    runpod peft ftfy imageio imageio-ffmpeg \
    "huggingface_hub[hf_transfer]"

RUN python3 -c "import torch,diffusers,transformers,peft,imageio_ffmpeg; print('VERSIONS torch',torch.__version__,'diffusers',diffusers.__version__,'transformers',transformers.__version__,'peft',peft.__version__)"

# ---------------------------------------------------------------------------
# WEIGHTS ARE BAKED IN. NO HF_HOME, NO NETWORK VOLUME.
#
# Same reasoning as the Lustify worker: a network volume PINS THE ENDPOINT TO
# ONE DATACENTER, and that is the production failure mode -- the endpoint scales
# to zero and then cannot find a machine in its one DC. RunPod's "Cached model"
# never reported a hit on the Z-Image endpoint. Baking is the only option that
# GUARANTEES the weights are present.
#
# THIS IS A MoE MODEL. Wan2.2 A14B ships TWO experts -- `transformer` (high
# noise, early steps) and `transformer_2` (low noise, late steps) -- so the repo
# is roughly double a single 14B. Expect a large image; the `du -sh` prints it.
#
# The 5B variant (Wan2.2-TI2V-5B-Diffusers) is deliberately NOT used: there is
# no distill LoRA for it. LightX2V's repo states its LoRAs "must be used with
# Wan2.2-I2V-A14B base model", so the 5B is stuck at ~50 steps, which measured
# out at roughly 100x the cost per clip. The A14B needs an 80GB card; that is
# the trade that was chosen.
# ---------------------------------------------------------------------------
ENV HF_HUB_ENABLE_HF_TRANSFER=1
ENV MODEL_REPO=Wan-AI/Wan2.2-T2V-A14B-Diffusers

# THE MODEL IS **NOT** BAKED. THIS IS THE OPPOSITE OF THE IMAGE WORKERS, AND IT
# IS DELIBERATE. Read this before "fixing" it back.
#
# RunPod's GitHub builder documents a HARD CAP: "Docker images cannot exceed
# 80 GB", plus a 30-minute limit on the docker build step. Baking this model
# produced a 118 GB image. There is no pre-flight size check -- the build
# succeeds, then hangs forever at "#17 exporting to oci image format" and
# eventually reports "Build Failed" with no reason, because RunPod exposes no
# build-error API at all. Three builds were lost to this on 2026-08-08.
#
# Halving it to bf16 (~60 GB) did not save it either: BuildKit writes layer
# blobs to the SAME builder disk, so peak usage is roughly 2-2.5x the tree size.
# The third build died at "#7 extracting" -- while unpacking the CUDA BASE
# IMAGE, before downloading a single weight -- which is what builder disk
# exhaustion looks like.
#
# So instead we use RunPod's CACHED MODELS feature: set the endpoint's "Model"
# field to $MODEL_REPO and RunPod pre-downloads it onto the host at
#     /runpod-volume/huggingface-cache/hub/models--Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/<hash>/
# The handler's tier-2 probe already resolves exactly that path. RunPod does not
# charge for the download, and if no cached host is free it delays the worker
# rather than billing you to wait.
#
# The LoRAs ARE still baked: 3.7 GB total, nowhere near any limit, and keeping
# them in the image means one less thing that has to be present at runtime.
# ---------------------------------------------------------------------------
# LoRAs: SPEED (distill) and CONTENT (nsfw). Baked, but SELECTED AT RUNTIME by
# filename via env, because:
#   - the exact distill filenames carry a version suffix that changes between
#     releases, so hardcoding one guarantees a future rebuild fails, and
#   - swapping the NSFW LoRA becomes an endpoint env change, not a rebuild.
#
# The whole repos are pulled and LISTED at build time. Read that listing in the
# build log and set WAN_LORA_SPEED_HIGH / _LOW / WAN_LORA_NSFW to real names.
# Nothing is hardcoded from a guess.
#
# diffusers auto-converts ComfyUI-format Wan LoRAs
# (_convert_non_diffusers_wan_lora_to_diffusers), so ComfyUI-only files from the
# wider ecosystem load fine through load_lora_weights().
# ---------------------------------------------------------------------------
RUN python3 -c "\
from huggingface_hub import snapshot_download; \
print('SPEED', snapshot_download('lightx2v/Wan2.2-Distill-Loras', local_dir='/models/loras/speed', allow_patterns=['*.safetensors']))" \
    && echo '--- AVAILABLE SPEED LORAS (set WAN_LORA_SPEED_HIGH/_LOW to one of these) ---' \
    && ls -la /models/loras/speed && du -sh /models/loras/speed

# NSFW LoRA — DR34ML4Y AIO, T2V pair only.
#
# WHY THIS REPO AND NOT THE PREVIOUS ONE. The build used to bake
# lopi999/Wan2.2-I2V_General-NSFW-LoRA. Read the name: **I2V**. It is trained to
# animate a still image you hand it, and this endpoint is TEXT-to-video. The
# author has no T2V variant of that LoRA — checked, 7 repos, none. So the model
# was being steered by weights trained for a different task, which is the most
# likely reason prompts did not land and output came back malformed.
#
# DR34ML4Y ships a real T2V pair. Confirmed from CivitAI's own API (model 1811313),
# where each version declares its base model explicitly rather than by filename:
#     DR34ML4Y_T2V_14B_HIGH_v2   base: Wan Video 2.2 T2V-A14B
#     DR34ML4Y_T2V_14B_LOW_v2    base: Wan Video 2.2 T2V-A14B
# Author on v2: "post training improvements ... turned T2V 14b from silver to gold."
#
# NOTE THE FILENAMES DIFFER BETWEEN THE TWO HOSTS. CivitAI calls them
# T2V_14b_HighNoise_v2.safetensors; the HF mirror renames them to
# DR34ML4Y_T2V_14B_HIGH_V2.safetensors. We pull from HF, so the HF names are the
# ones that go in WAN_LORA_NSFW_HIGH / _LOW.
#
# allow_patterns is narrowed to the two T2V files on purpose: the repo also holds
# I2V and 5B TI2V weights, and baking nine files to use two is dead image size —
# and, worse, leaves the wrong-mode files sitting there for someone to point an
# env var at by mistake.
RUN python3 -c "\
from huggingface_hub import snapshot_download; \
print('NSFW', snapshot_download('lopi999/Wan2.2-DR34ML4Y-AIO_NSFW-LoRA', local_dir='/models/loras/nsfw', allow_patterns=['DR34ML4Y_T2V_14B_*_V2.safetensors']))" \
    && echo '--- AVAILABLE NSFW LORAS (set WAN_LORA_NSFW_HIGH/_LOW to one of these) ---' \
    && ls -la /models/loras/nsfw && du -sh /models/loras/nsfw \
    && test -f /models/loras/nsfw/DR34ML4Y_T2V_14B_HIGH_V2.safetensors \
    && test -f /models/loras/nsfw/DR34ML4Y_T2V_14B_LOW_V2.safetensors \
    && echo 'NSFW T2V PAIR OK'

# NO BUILD-TIME PIPELINE PROOF. The image contains no model weights, so there
# is nothing to load. That check has to move to the first cold start; the
# handler logs which of the three weight sources it resolved, and a failure
# there names the path it tried.
COPY wan_handler.py /handler.py
CMD ["python3", "-u", "/handler.py"]
