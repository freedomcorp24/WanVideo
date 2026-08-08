import os
import glob
import base64
import tempfile

import torch
import runpod
from diffusers import WanPipeline, UniPCMultistepScheduler
from diffusers.utils import export_to_video

MODEL = os.environ.get("MODEL_REPO", "Wan-AI/Wan2.2-T2V-A14B-Diffusers")

# ---------------------------------------------------------------------------
# WHERE THE WEIGHTS COME FROM - three tiers, degrading safely. Same shape as the
# Lustify worker, same reasoning: RunPod serverless container disk is EPHEMERAL,
# so anything downloaded at runtime is re-downloaded on EVERY cold worker, and a
# network volume fixes persistence at the cost of pinning the endpoint to ONE
# datacenter - which is the thing that actually breaks in production.
#
#   1. /models/wan       baked into the image by the Dockerfile. Normal path.
#   2. RunPod host cache if the endpoint has a "Cached model" set.
#   3. the HF repo id    last resort; slow, but a worker that boots slowly beats
#                        a worker that does not boot.
# ---------------------------------------------------------------------------
BAKED = "/models/wan"
CACHE_ROOT = "/runpod-volume/huggingface-cache/hub"


def cached_snapshot(model_id):
    """Resolve RunPod's on-host snapshot dir, or None. Never raises."""
    try:
        org, name = model_id.split("/", 1)
        root = os.path.join(CACHE_ROOT, "models--%s--%s" % (org, name))
        if not os.path.isdir(root):
            return None
        snap = None
        ref = os.path.join(root, "refs", "main")
        if os.path.isfile(ref):
            with open(ref) as fh:
                snap = os.path.join(root, "snapshots", fh.read().strip())
        if not snap or not os.path.isdir(snap):
            found = sorted(glob.glob(os.path.join(root, "snapshots", "*")))
            snap = found[0] if found else None
        if snap and os.path.isfile(os.path.join(snap, "model_index.json")):
            return snap
    except Exception as e:
        print("cache probe failed: %s" % e, flush=True)
    return None


if os.path.isfile(os.path.join(BAKED, "model_index.json")):
    source = BAKED
    print("Loading Wan from BAKED image weights: %s" % BAKED, flush=True)
else:
    snap = cached_snapshot(MODEL)
    if snap:
        source = snap
        print("Loading Wan from RunPod host cache: %s" % snap, flush=True)
    else:
        source = MODEL
        print("No baked weights and no host cache - downloading from HuggingFace "
              "(slow cold start, and re-downloaded on EVERY cold worker)", flush=True)

# bfloat16, not float16. Wan's own diffusers examples use bf16, and the repo
# ships fp32 weights - fp16 risks overflow in the T5-family text encoder.
pipe = WanPipeline.from_pretrained(source, torch_dtype=torch.bfloat16)

# flow_shift=8.0 is the value diffusers' own Wan 2.2 + LightX2V recipe uses
# (PR #12040), and it matters more at low step counts than at 40.
FLOW_SHIFT = float(os.environ.get("WAN_FLOW_SHIFT", "8.0"))
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=FLOW_SHIFT)
pipe.to("cuda")

IS_MOE = getattr(pipe, "transformer_2", None) is not None
print("Pipeline ready. MoE second expert: %s" % IS_MOE, flush=True)

# ---------------------------------------------------------------------------
# LoRAs. Filenames come from ENV, never hardcoded - the distill releases carry a
# version suffix that changes, and the NSFW one should be swappable without a
# rebuild. The Dockerfile lists both directories in the build log; set these to
# names from that listing.
#
# THE MoE TRAP: Wan 2.2 A14B has TWO transformers. load_lora_weights() targets
# `transformer` only. If the LoRA is not ALSO loaded into `transformer_2` it
# applies to the early (high-noise) steps and silently does nothing for the late
# ones - which for a SPEED lora means it does not actually speed anything up,
# and for an NSFW lora means the content drifts back over the denoise. Both are
# failures that produce output rather than an error, so they are easy to miss.
#
# THE STRENGTH TRAP: the high-noise expert is what sets MOTION, and a distill
# lora at full strength there is exactly what flattens video into a "live
# wallpaper". The community fix is 0.6-0.8 on high, 1.0 on low. Hence two
# separate scales.
# ---------------------------------------------------------------------------
SPEED_DIR = "/models/loras/speed"
NSFW_DIR = "/models/loras/nsfw"

# BOTH lora families ship as a HIGH/LOW PAIR, one per expert. The build log
# listing confirmed it for both:
#     wan2.2_t2v_A14b_{high,low}_noise_lora_rank64_lightx2v_4step_1217
#     NSFW-22-{H,L}-e8
# So each family gets two slots. Loading one file into both experts would put
# the high-noise weights into the low-noise transformer -- output, not an error,
# which is the kind of wrong that never gets noticed.
L_SPEED_HIGH = os.environ.get("WAN_LORA_SPEED_HIGH", "").strip()
L_SPEED_LOW = os.environ.get("WAN_LORA_SPEED_LOW", "").strip()
L_NSFW_HIGH = os.environ.get("WAN_LORA_NSFW_HIGH", "").strip()
L_NSFW_LOW = os.environ.get("WAN_LORA_NSFW_LOW", "").strip()

SPEED_SCALE_HIGH = float(os.environ.get("WAN_SPEED_SCALE_HIGH", "0.7"))
SPEED_SCALE_LOW = float(os.environ.get("WAN_SPEED_SCALE_LOW", "1.0"))
NSFW_SCALE_HIGH = float(os.environ.get("WAN_NSFW_SCALE_HIGH", "1.0"))
NSFW_SCALE_LOW = float(os.environ.get("WAN_NSFW_SCALE_LOW", "1.0"))

_loaded = []


def _load_lora(directory, filename, adapter, expert):
    """Load ONE lora file into ONE expert.

    expert="high" -> `transformer`     (early steps; sets MOTION and most content)
    expert="low"  -> `transformer_2`   (late steps; sets DETAIL and finish)

    NEVER raises - a worker that generates a slightly wrong video beats a worker
    that 500s every request. A missing file is logged loudly and skipped."""
    if not filename:
        return False
    path = os.path.join(directory, filename)
    if not os.path.isfile(path):
        print("LORA MISSING: %s - skipping (check the build log listing)" % path, flush=True)
        return False
    if expert == "low" and not IS_MOE:
        print("LORA SKIPPED %s: no transformer_2 on this pipeline" % filename, flush=True)
        return False
    try:
        if expert == "low":
            pipe.load_lora_weights(path, adapter_name=adapter, load_into_transformer_2=True)
        else:
            pipe.load_lora_weights(path, adapter_name=adapter)
        print("LORA loaded: %s -> %s (expert=%s)" % (filename, adapter, expert), flush=True)
        return True
    except Exception as e:
        print("LORA FAILED %s: %s" % (filename, e), flush=True)
        return False


if _load_lora(SPEED_DIR, L_SPEED_HIGH, "speed_high", "high"):
    _loaded.append(("speed_high", SPEED_SCALE_HIGH))
if _load_lora(SPEED_DIR, L_SPEED_LOW, "speed_low", "low"):
    _loaded.append(("speed_low", SPEED_SCALE_LOW))
if _load_lora(NSFW_DIR, L_NSFW_HIGH, "nsfw_high", "high"):
    _loaded.append(("nsfw_high", NSFW_SCALE_HIGH))
if _load_lora(NSFW_DIR, L_NSFW_LOW, "nsfw_low", "low"):
    _loaded.append(("nsfw_low", NSFW_SCALE_LOW))

DISTILLED = any(n.startswith("speed") for n, _ in _loaded)
if _loaded:
    pipe.set_adapters([n for n, _ in _loaded], adapter_weights=[w for _, w in _loaded])
    print("Adapters active: %s" % _loaded, flush=True)
else:
    print("NO LoRAs active - running the base model. Set WAN_LORA_SPEED_HIGH/_LOW "
          "and WAN_LORA_NSFW_HIGH/_LOW to names from the build log listing, or "
          "expect ~40 steps to be needed.", flush=True)

# Presets. Env so they can be retuned after measuring real output, with an
# endpoint restart instead of a rebuild.
#   fast  - distill loras on, CFG 1.0. 4 is what the loras are TRAINED for, but
#           4 flattens motion; 12 is the working default.
#   best  - distill off, real CFG. Returns flatten above ~25.
STEPS_FAST = int(os.environ.get("WAN_STEPS_FAST", "12"))
STEPS_BEST = int(os.environ.get("WAN_STEPS_BEST", "22"))
GUIDANCE_FAST = float(os.environ.get("WAN_GUIDANCE_FAST", "1.0"))
GUIDANCE_BEST = float(os.environ.get("WAN_GUIDANCE_BEST", "4.0"))
DEFAULT_FRAMES = int(os.environ.get("WAN_FRAMES", "81"))
DEFAULT_W = int(os.environ.get("WAN_WIDTH", "832"))
DEFAULT_H = int(os.environ.get("WAN_HEIGHT", "480"))
DEFAULT_FPS = int(os.environ.get("WAN_FPS", "16"))


def _round16(v):
    """export_to_video uses macro_block_size=16, so both dimensions must be
    divisible by 16 or the encode is silently resized."""
    v = int(v)
    return max(16, (v // 16) * 16)


def _frames_4k1(n):
    """Wan requires num_frames == 4k+1. 80 or 82 raise; 81 works."""
    n = max(5, int(n))
    return ((n - 1) // 4) * 4 + 1


def handler(event):
    inp = event.get("input", {})

    prompt = inp.get("prompt", "")
    negative = inp.get("negative_prompt", "")
    quality = str(inp.get("quality", "fast")).lower()

    if quality == "best":
        steps = int(inp.get("steps", STEPS_BEST))
        guidance = float(inp.get("guidance", GUIDANCE_BEST))
        # Best means the DISTILL loras come off - that is the whole difference.
        # Keep any content lora; it is not what is limiting motion.
        if DISTILLED:
            keep = [(n, w) for n, w in _loaded if not n.startswith("speed")]
            if keep:
                pipe.set_adapters([n for n, _ in keep], adapter_weights=[w for _, w in keep])
            else:
                pipe.disable_lora()
    else:
        steps = int(inp.get("steps", STEPS_FAST))
        guidance = float(inp.get("guidance", GUIDANCE_FAST))
        if _loaded:
            pipe.set_adapters([n for n, _ in _loaded], adapter_weights=[w for _, w in _loaded])

    width = _round16(inp.get("width", DEFAULT_W))
    height = _round16(inp.get("height", DEFAULT_H))
    frames = _frames_4k1(inp.get("num_frames", DEFAULT_FRAMES))
    fps = int(inp.get("fps", DEFAULT_FPS))
    seed = inp.get("seed")

    gen = torch.Generator("cuda").manual_seed(int(seed)) if seed is not None else None

    kw = dict(
        prompt=prompt,
        negative_prompt=negative,
        height=height,
        width=width,
        num_frames=frames,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=gen,
    )
    # The MoE low-noise expert takes its own guidance. Passing it only when the
    # pipeline actually has a second expert keeps this working if the model is
    # ever swapped for a dense one.
    if IS_MOE:
        kw["guidance_scale_2"] = float(inp.get("guidance_2", guidance))

    print("generate q=%s steps=%d cfg=%.2f %dx%d frames=%d fps=%d"
          % (quality, steps, guidance, width, height, frames, fps), flush=True)

    result = pipe(**kw).frames[0]

    # export_to_video returns a PATH, never bytes, and needs imageio-ffmpeg.
    # An explicit path is used rather than letting it invent a temp name.
    out = os.path.join(tempfile.mkdtemp(), "out.mp4")
    export_to_video(result, out, fps=fps)
    with open(out, "rb") as fh:
        data = fh.read()
    try:
        os.remove(out)
    except OSError:
        pass

    print("done bytes=%d" % len(data), flush=True)
    # video_base64 mirrors the image workers' image_base64 so the gateway keeps
    # one shape for both.
    return {"video_base64": base64.b64encode(data).decode(), "mime": "video/mp4",
            "width": width, "height": height, "num_frames": frames, "fps": fps,
            "steps": steps, "quality": quality}


runpod.serverless.start({"handler": handler})
