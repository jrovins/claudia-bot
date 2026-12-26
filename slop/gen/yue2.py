"""Local provider: YuE2-3B music generation through the local ComfyUI HTTP API (B.3).

YuE2 is a different architecture from H3: a CheckpointLoaderSimple (the 3B model is its own
autoregressive text encoder — it plans an ABC score, then codec tokens) -> YuE2GenerateMusic
(conditioning + generated seconds) -> KSampler (diffusion over an empty YuE2 latent) ->
VAEDecodeAudio -> SaveAudioAdvanced (flac). The SheetSage2 audio encoder transcribes a
reference song into an editable ABC score for covers (the official Comfy-Org
"Music Cover (YuE2)" template topology).

Two modes:
  original  style + lyrics -> full ABC plan -> render (no reference audio)
  cover     style + lyrics + reference audio -> SheetSage2 melody ABC -> render

No tunnel, no hosting, no money: the only cost is time on the render GPUs. The GPU hand-off
and per-render ComfyUI lifecycle are shared with the H3 provider (comfyui.py).

Env:
  SLOP_COMFYUI_URL / SLOP_COMFYUI_INPUT_DIR / SLOP_OLLAMA_HANDOFF_MODEL  (as in comfyui.py)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..config import SlopError
from . import comfyui
from . import store
from .song import next_n, to_master

MODEL = "yue2-3b"
CHECKPOINT = "yue2_3b_int8_convrot.safetensors"
AUDIO_ENCODER = "sheetsage2_bf16.safetensors"
SAVE_NODE = "10"               # SaveAudioAdvanced node id in the workflow below

# measured on this machine (B.5, 2026-12-13): 30-90 s songs take 65-86 s including the
# cold ComfyUI start + hand-off; ~4.5 GB on one render GPU, flat 45-90 s. A 3-5 min full song
# is untested.
EST_MIN = {"clip": 2, "full": 5}


# YuE2 only recognises plain section tags ([Verse], [Chorus], [Bridge], ...).
# Numbering and stage directions ("[Verse 1 - spoken, deadpan]") are ignored as
# section boundaries, so strip them down to the bare tag before building the graph.
_SECTION_MAP = {
    "verse": "Verse", "chorus": "Chorus", "bridge": "Bridge", "intro": "Intro",
    "outro": "Outro", "pre-chorus": "Pre-Chorus", "post-chorus": "Post-Chorus",
    "hook": "Hook", "drop": "Drop", "refrain": "Refrain", "break": "Break",
    "solo": "Solo", "instrumental": "Instrumental",
}

def normalize_lyrics(lyrics: str) -> str:
    """Reduce bracketed section tags to YuE2's plain form.
    "[Verse 1 - spoken, deadpan]" -> "[Verse]"; unknown tags keep their first word."""
    import re
    def _fix(m):
        inner = m.group(1).strip()
        head = re.split(r"\s+[-:]\s*|[,]", inner, 1)[0].strip().lower()
        if head in _SECTION_MAP:
            return "[" + _SECTION_MAP[head] + "]"
        for key in _SECTION_MAP:
            if " " in key and key in head:
                return "[" + _SECTION_MAP[key] + "]"
        for word in head.split():
            if word in _SECTION_MAP:
                return "[" + _SECTION_MAP[word] + "]"
        return "[" + (head.split()[0].title() if head else "Verse") + "]"
    return re.sub(r"\[([^\]]+)\]", _fix, lyrics)


def build_workflow(*, style: str, lyrics: str, seconds: float, seed: int,
                   ref_audio: str | None = None, prefix: str = "claudia/yue2") -> dict:
    """Map a song request onto the YuE2 graph (original: no reference; cover: SheetSage2
    melody ABC from the reference)."""
    if not style.strip():
        raise SlopError("empty YuE2 style: describe the genre, voice, tempo, instruments, mood")
    lyrics = normalize_lyrics(lyrics)
    wf = {
        "1":  {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CHECKPOINT}},
        "2":  {"class_type": "AudioEncoderLoader", "inputs": {"audio_encoder_name": AUDIO_ENCODER}},
        "25": {"class_type": "YuE2GenerateMusic", "inputs": {
            "clip": ["1", 1], "style": style.strip(), "lyrics": lyrics.strip(), "abc": "",
            "seed": seed, "mode": "melody" if ref_audio else "full", "max_duration": seconds,
            "temperature": 1.0, "top_p": 0.95, "top_k": 100, "repetition_penalty": 1.2}},
        "18": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["25", 0]}},
        "5":  {"class_type": "EmptyYuE2LatentAudio", "inputs": {"seconds": seconds, "batch_size": 1}},
        "8":  {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "seed": seed, "steps": 32, "cfg": 1.0,
            "sampler_name": "dpm_2", "scheduler": "sgm_uniform",
            "positive": ["25", 0], "negative": ["18", 0], "latent_image": ["5", 0], "denoise": 1.0}},
        "9":  {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SaveAudioAdvanced", "inputs": {"audio": ["9", 0],
                                                            "filename_prefix": prefix, "format": "flac"}},
    }
    if ref_audio:
        wf["45"] = {"class_type": "LoadAudio", "inputs": {"audio": ref_audio}}
        wf["41"] = {"class_type": "SheetSage2AudioToABC", "inputs": {"audio_encoder": ["2", 0],
                                                                   "audio": ["45", 0], "mode": "melody"}}
        wf["25"]["inputs"]["abc"] = ["41", 0]
    return wf


def _stage_ref(pdir: Path, cid: str, ref: str | None) -> str | None:
    """Copy a reference song into ComfyUI's input dir (covers only); return its input name."""
    if not ref:
        return None
    src = Path(ref) if Path(ref).is_absolute() else store.absp(pdir, ref)
    if not src.is_file():
        raise SlopError(f"reference song not found: {src}")
    in_dir = comfyui.input_dir()
    in_dir.mkdir(parents=True, exist_ok=True)
    dst = in_dir / f"claudia_{cid}_ref{src.suffix}"
    shutil.copyfile(src, dst)
    return dst.name


def generate(pdir: Path, *, style: str, lyrics: str = "", seconds: float = 30.0,
             ref: str | None = None, seed: int | None = None, yes: bool = False,
             as_song: bool = True) -> dict:
    """Local YuE2 render: stage (cover reference), submit, poll, download the flac,
    convert to the 44.1 kHz stereo master. $0 — time on the render GPUs only."""
    if not yes:
        raise SlopError("local YuE2 generation costs $0 but ~{m} min on the render GPUs: show the "
                        "style/lyrics to the user and re-run with --yes".format(m=EST_MIN["full"] if seconds > 90 else EST_MIN["clip"]))
    seed = int(seed or 42)
    ref_name = _stage_ref(pdir, "song", ref)
    wf = build_workflow(style=style, lyrics=lyrics, seconds=seconds, seed=seed,
                        ref_audio=ref_name, prefix=f"claudia/yue2-song")
    comfyui.check_capacity("yue2")   # fail fast on an under-provisioned machine, before the hand-off
    comfyui.teardown()
    comfyui.handoff()
    comfyui.ensure_running()
    try:
        data = json.loads(comfyui._http("POST", "/prompt", {"prompt": wf}))
        if "error" in data:
            raise SlopError("ComfyUI rejected the YuE2 workflow: " + json.dumps(data["error"])[:600])
        prompt_id = data["prompt_id"]
        entry = comfyui.poll_wait(prompt_id, wait_s=7200)
        if entry.get("_error"):
            raise SlopError("YuE2 render failed: " + json.dumps(entry["_error"])[:600])
        if not (entry.get("status") or {}).get("completed"):
            raise SlopError("YuE2 render did not complete in time")
        ad = pdir / "audio"; ad.mkdir(parents=True, exist_ok=True)
        flac = ad / f"yue2-{next_n(ad, 'yue2')}.flac"
        comfyui.download_output(entry, flac, save_node=SAVE_NODE)
        comfyui.teardown()
        out = {"flac": str(flac), "model": MODEL, "cost_usd": 0.0, "est_usd": 0.0,
               "mode": "cover" if ref_name else "original", "seconds": seconds}
        if as_song:
            out["song"] = str(to_master(flac, ad / "song.wav"))
    finally:
        comfyui.restore()   # handoff() stopped the Ollama service; bring it back (no-op if already up)
    return out
