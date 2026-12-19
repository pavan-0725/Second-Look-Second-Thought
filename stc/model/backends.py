"""Per-model settings: which checkpoint, how frames reach the model, what LoRA adapts, what else is trained.

Prompts are built once, model-independently, as Qwen-style chat content (prompts.frames_content): text, then
alternating {"type": "text", "text": "t=3.2s"} and {"type": "image"} items, then the question. Each backend turns
that content and the frame paths into model inputs:

  interleaved  (Qwen3-VL)      timestamped images interleaved with the text, as written.
  video_text   (LLaVA-OV)      the frames as one video (pooled to 196 tokens per frame; as images each frame would
                               cost ~730+ tokens), with the timestamps listed in the text in the same order.
  video_native (Molmo2)        the frames as one video with their timestamps as video metadata; Molmo2's processor
                               writes each frame's time in front of its tokens (its native video format).

The model is chosen by the environment variable STC_MODEL (a key of SPECS; default qwen3vl2b), so every script that
uses runner.MODEL / runner.Runner picks it up without new arguments.
"""
import os
import re

import numpy as np

SPECS = {
    "qwen3vl2b": dict(
        id="Qwen/Qwen3-VL-2B-Instruct", mode="interleaved", remote=False, attn="sdpa",
        lora=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        proj=("visual", "merger")),                     # vision-language merger (trained with the adapter)
    "llavaov7b": dict(
        id="llava-hf/llava-onevision-qwen2-7b-ov-hf", mode="video_text", remote=False, attn="sdpa",
        lora=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        proj=("multi_modal_projector",)),
    "molmo2_4b": dict(
        id="allenai/Molmo2-4B", mode="video_native", remote=True, attn=None,
        lora=r".*transformer\.blocks\.\d+\..*\.(att_proj|attn_out|ff_proj|ff_out)$",   # text blocks only
        proj=("image_projector",)),                     # (vision blocks are transformer.resblocks: not matched)
}
KEY = os.environ.get("STC_MODEL", "qwen3vl2b")
if KEY not in SPECS:
    raise SystemExit(f"STC_MODEL={KEY!r}: expected one of {sorted(SPECS)}")


def spec(model_id=None):
    """The spec for a checkpoint id or key (default: the STC_MODEL one)."""
    if model_id is None:
        return SPECS[KEY]
    for k, s in SPECS.items():
        if model_id in (k, s["id"]):
            return s
    raise SystemExit(f"no backend spec for model {model_id!r}")


def is_projector(sp, name):
    """True for parameters of the vision-to-language projector trained alongside the LoRA adapter."""
    return all(p in name for p in sp["proj"])


def load_kwargs(sp):
    kw = {"trust_remote_code": True} if sp["remote"] else {}
    if sp["attn"]:
        kw["attn_implementation"] = sp["attn"]
    return kw


def proc_kwargs(sp):
    return {"trust_remote_code": True} if sp["remote"] else {}


_TS = re.compile(r"^t=([0-9.]+)s$")


def split_content(content):
    """Qwen-style content -> (text before the frames, frame timestamps, text after the frames)."""
    pre, post, times, seen_image = [], [], [], False
    for c in content:
        if c["type"] == "image":
            seen_image = True
            continue
        m = _TS.match(c["text"].strip())
        if m:
            times.append(float(m.group(1)))
        elif seen_image:
            post.append(c["text"])
        else:
            pre.append(c["text"])
    return "".join(pre), times, "".join(post)


def _messages(sp, content, target=None):
    """Chat messages for this backend (+ the assistant reply when a training target is given)."""
    if sp["mode"] == "interleaved":
        user = content
    else:
        pre, times, post = split_content(content)
        if sp["mode"] == "video_text":
            ts = ", ".join(f"{t:.1f}" for t in times)
            user = [{"type": "text", "text": pre + f"Frame timestamps in seconds, in order: {ts}.\n"},
                    {"type": "video"}, {"type": "text", "text": post}]
        else:                                           # video_native: Molmo2 places the video before the text
            user = [{"type": "video"}, {"type": "text", "text": pre + post}]
    msgs = [{"role": "user", "content": user}]
    if target is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
    return msgs


def _visual_kwargs(sp, content, images, fps=10.0):
    """Processor keyword arguments that carry the frames."""
    if sp["mode"] == "interleaved":
        return {"images": images or None}
    if not images:                                      # text-only prompts (textcot)
        return {}
    frames = np.stack([np.asarray(im) for im in images])            # (T, H, W, 3)
    if sp["mode"] == "video_text":
        return {"videos": [frames], "do_sample_frames": False}
    from transformers.video_utils import VideoMetadata
    _, times, _ = split_content(content)
    h, w = frames.shape[1:3]
    meta = VideoMetadata(total_num_frames=len(frames), fps=fps, width=w, height=h,
                         duration=(max(times) if times else 0.0) + 1.0 / fps,
                         frames_indices=[round(t * fps) for t in times])     # timestamps = frames_indices / fps
    return {"videos": frames, "video_metadata": meta, "do_sample_frames": False}


END = "<|im_end|>"      # end-of-turn token of all three models (Qwen2/Qwen3 tokenizers; Molmo2's eos id 151645)


def chat_text(proc, sp, content, target=None):
    """Prompt text ending with the assistant header, or prompt + reply when `target` is given.

    Qwen3-VL keeps its own template for the reply (as in step 1.6). The LLaVA-OV and Molmo2 templates render the
    reply differently from the generation prompt (LLaVA-OV: 'assistant ' + '\\n' vs 'assistant\\n'; Molmo2: no end
    token), so for them the reply is appended to the exact generation prompt, followed by the end-of-turn token."""
    if target is not None and sp["mode"] != "interleaved":
        return chat_text(proc, sp, content) + target + END
    msgs = _messages(sp, content, target)
    return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=target is None)


def inputs(proc, sp, content, images, target=None, text=None):
    """Tokenized model inputs (BatchFeature, batch 1) for a prompt, or prompt + reply when `target` is given."""
    text = text if text is not None else chat_text(proc, sp, content, target)
    return proc(text=[text], return_tensors="pt", **_visual_kwargs(sp, content, images))


def to_device(batch, model, sp):
    """Move inputs to the model. Qwen3-VL: exactly as in all earlier runs (device only; frozen results stay
    reproducible). LLaVA-OV / Molmo2: float inputs (pixel values) also take the model's dtype."""
    if sp["mode"] == "interleaved":
        return batch.to(model.device)
    dt = next(p for p in model.parameters() if p.is_floating_point()).dtype
    return {k: (v.to(model.device, dt) if v.is_floating_point() else v.to(model.device)) if hasattr(v, "to") else v
            for k, v in batch.items()}


def decode(proc, ids):
    tok = getattr(proc, "tokenizer", proc)
    return tok.decode(ids, skip_special_tokens=True)
