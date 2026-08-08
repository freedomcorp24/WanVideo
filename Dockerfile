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

RUN python3 -c "\
import os; from huggingface_hub import snapshot_download; \
p = snapshot_download(os.environ['MODEL_REPO'], \
        local_dir='/models/wan', \
        allow_patterns=['*.json','*.txt','*.model','*.safetensors']); \
print('BAKED', p)" && du -sh /models/wan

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

RUN python3 -c "\
from huggingface_hub import snapshot_download; \
print('NSFW', snapshot_download('lopi999/Wan2.2-I2V_General-NSFW-LoRA', local_dir='/models/loras/nsfw', allow_patterns=['*.safetensors']))" \
    && echo '--- AVAILABLE NSFW LORAS (set WAN_LORA_NSFW to one of these) ---' \
    && ls -la /models/loras/nsfw && du -sh /models/loras/nsfw

# PROVE THE PIPELINE LOADS AT BUILD TIME, NOT ON A COLD WORKER AT 2AM.
# Same rule as the Lustify worker. Built on CPU with low_cpu_mem_usage so the
# builder does not need 80GB of RAM; this checks the repo layout and the
# safetensors filter, which is what actually breaks.
RUN python3 -c "\
import torch; from diffusers import WanPipeline; \
p = WanPipeline.from_pretrained('/models/wan', torch_dtype=torch.bfloat16, low_cpu_mem_usage=True); \
print('PIPELINE LOADS OK  MoE second expert present:', getattr(p,'transformer_2',None) is not None)"

COPY wan_handler.py /handler.py
CMD ["python3", "-u", "/handler.py"]
