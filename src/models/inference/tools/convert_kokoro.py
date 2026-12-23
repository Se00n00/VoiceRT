"""Convert Kokoro-82M PyTorch checkpoints (model + voice packs) to safetensors.

Run with the project's Python venv that provides torch + safetensors:
  .venv/bin/python tools/convert_kokoro.py --voice af_heart
Outputs land in `VOICERT_KOKORO_CONVERTED_DIR` or next to the HF cache
(`<hub>/models--hexgrad--Kokoro-82M/kokoro_converted/`). Rust inference only
reads the resulting f32 safetensors, never torch.
"""

import argparse
import gc
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = "hexgrad/Kokoro-82M"
MODEL_FILE = "kokoro-v1_0.pth"
COMPONENTS = ("bert", "bert_encoder", "predictor", "decoder", "text_encoder")


def hub_cache_dir() -> Path:
    env = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env:
        return Path(env).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def find_snapshot() -> Path:
    env = os.environ.get("VOICERT_KOKORO_SNAPSHOT") or os.environ.get("KOKORO_SNAPSHOT")
    if env and Path(env).is_dir():
        return Path(env)
    model_dir = hub_cache_dir() / f"models--{REPO.replace('/', '--')}"
    snapshots = model_dir / "snapshots"
    if not snapshots.is_dir():
        raise SystemExit(f"Kokoro snapshot directory not found: {snapshots}")
    ref_main = model_dir / "refs" / "main"
    candidates = []
    if ref_main.is_file():
        rev = ref_main.read_text().strip()
        if (snapshots / rev / MODEL_FILE).is_file():
            return snapshots / rev
    for p in sorted(snapshots.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if (p / MODEL_FILE).is_file():
            candidates.append(p)
    if not candidates:
        raise SystemExit(f"No snapshot containing {MODEL_FILE} under {snapshots}")
    return candidates[0]


def converted_dir(snapshot: Path) -> Path:
    env = os.environ.get("VOICERT_KOKORO_CONVERTED_DIR")
    if env:
        return Path(env).expanduser()
    return snapshot.parent.parent / "kokoro_converted"


def convert_model(snapshot: Path, out_dir: Path) -> None:
    src = snapshot / MODEL_FILE
    raw = torch.load(src, map_location="cpu", weights_only=True)
    out = {}
    for comp in COMPONENTS:
        sd = raw.get(comp)
        if not isinstance(sd, dict):
            continue
        norm = {}
        for k, v in sd.items():
            key = k[7:] if k.startswith("module.") else k
            norm[key] = v
        for k in list(norm.keys()):
            if not k.endswith("weight_v"):
                continue
            base = k[: -len("weight_v")]
            gk = base + "weight_g"
            if gk not in norm:
                continue
            v = norm[k].float()
            g = norm[gk].float()
            dims = [i for i in range(v.dim()) if i != 0]
            denom = torch.linalg.vector_norm(v, dim=dims, keepdim=True).clamp_min(1e-12)
            w = v * (g / denom)
            norm[base + "weight"] = w.contiguous()
            del norm[k]
            del norm[gk]
        for k, v in norm.items():
            if not torch.is_tensor(v):
                continue
            out[f"{comp}.{k}"] = v.detach().float().contiguous().cpu()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "model.safetensors.tmp"
    save_file(out, str(tmp))
    os.replace(tmp, out_dir / "model.safetensors")
    cfg = snapshot / "config.json"
    if cfg.is_file():
        shutil.copyfile(cfg, out_dir / "config.json")
    meta = {
        "source": str(src),
        "size": src.stat().st_size,
        "mtime_ns": src.stat().st_mtime_ns,
        "tensors": len(out),
        "weights": int(sum(v.numel() for v in out.values())),
    }
    (out_dir / "model.json").write_text(json.dumps(meta, indent=2))
    print(f"model -> {out_dir / 'model.safetensors'} ({meta['tensors']} tensors, {meta['weights']} params)")


def convert_voice(snapshot: Path, out_dir: Path, voice: str) -> None:
    src = snapshot / "voices" / f"{voice}.pt"
    if not src.is_file():
        raise SystemExit(f"voice not found: {src}")
    pack = torch.load(src, map_location="cpu", weights_only=True)
    if isinstance(pack, dict):
        pack = pack.get(voice, pack.get("voice", next(iter(pack.values()))))
    if not torch.is_tensor(pack):
        raise SystemExit(f"unexpected voice pack type: {type(pack)}")
    pack = pack.detach().float().contiguous().cpu()
    if pack.dim() == 3 and pack.shape[1] == 1:
        pack = pack[:, 0, :].contiguous()
    voices_dir = out_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    tmp = voices_dir / f"{voice}.safetensors.tmp"
    save_file({"voice": pack}, str(tmp))
    os.replace(tmp, voices_dir / f"{voice}.safetensors")
    print(f"voice {voice} -> {voices_dir / (voice + '.safetensors')} {tuple(pack.shape)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", action="append", default=[], help="voice name (repeatable / comma-separated)")
    ap.add_argument("--all-voices", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    snapshot = find_snapshot()
    out_dir = converted_dir(snapshot)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out = out_dir / "model.safetensors"
    if args.force or not model_out.is_file():
        convert_model(snapshot, out_dir)
    else:
        print(f"model already converted: {model_out}")
    voices = []
    for v in args.voice:
        voices.extend(x.strip() for x in v.split(",") if x.strip())
    if args.all_voices:
        voices.extend(p.stem for p in sorted((snapshot / "voices").glob("*.pt")))
    seen = set()
    for voice in voices:
        if voice in seen:
            continue
        seen.add(voice)
        out = out_dir / "voices" / f"{voice}.safetensors"
        if args.force or not out.is_file():
            convert_voice(snapshot, out_dir, voice)
        else:
            print(f"voice already converted: {out}")
    gc.collect()


if __name__ == "__main__":
    main()
