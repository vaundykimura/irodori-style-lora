# -*- coding: utf-8 -*-
"""ベースライン/LoRA後 共通の評価マトリクス実行スクリプト（モデル1回ロードのバッチ版）。

Irodori-TTS リポジトリ直下で実行する前提:
  cd Irodori-TTS && uv run --no-sync python ../eval/run_eval.py --tag baseline
LoRA後:
  ... run_eval.py --tag lora_r16 --lora-adapter path/to/adapter
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "Irodori-TTS"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import torch
from huggingface_hub import hf_hub_download
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    save_wav,
)

HERE = Path(__file__).parent
MATRIX = HERE / "eval_matrix.json"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, help="出力ディレクトリ名 (baseline / lora_r16 等)")
    p.add_argument("--checkpoint", default="Aratako/Irodori-TTS-600M-v3-VoiceDesign")
    p.add_argument("--lora-adapter", default=None)
    p.add_argument("--ref-wav", default=None, help="指定時は声クローン込み評価")
    p.add_argument("--precision", default="bf16", choices=["fp32", "bf16"])
    p.add_argument("--num-steps", type=int, default=40)
    p.add_argument("--seed", type=int, default=None, help="未指定時はeval_matrix.jsonのseed")
    p.add_argument("--only", default=None, help="cap4 等でフィルタ（部分一致）")
    p.add_argument("--skip-emoji-probe", action="store_true")
    args = p.parse_args()

    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    seed = args.seed if args.seed is not None else matrix["seed"]

    out_dir = HERE / "outputs" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []  # (job_id, text, caption)
    for cap_id, caption in matrix["captions"].items():
        for sent_id, text in matrix["sentences"].items():
            jobs.append((f"{cap_id}__{sent_id}", text, caption))
    if not args.skip_emoji_probe:
        probe = matrix["emoji_probe"]
        neutral_cap = matrix["captions"]["cap1_neutral"]
        for k, e in enumerate(probe["emojis"], 1):
            text = probe["carrier"].replace("{E}", e)
            jobs.append((f"probe{k:02d}_{e}", text, neutral_cap))
    if args.only:
        jobs = [j for j in jobs if args.only in j[0]]

    checkpoint_path = hf_hub_download(repo_id=args.checkpoint, filename="model.safetensors")
    print(f"[eval] checkpoint: {checkpoint_path}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=checkpoint_path,
            model_device=device,
            model_precision=args.precision,
            codec_device=device,
            codec_precision=args.precision,
        )
    )
    print(f"[eval] runtime loaded on {device}, {len(jobs)} jobs -> {out_dir}", flush=True)

    manifest_path = out_dir / "manifest.csv"
    results = []
    for i, (job_id, text, caption) in enumerate(jobs, 1):
        out_wav = out_dir / f"{job_id}.wav"
        if out_wav.exists():
            print(f"[{i}/{len(jobs)}] skip (exists): {job_id}", flush=True)
            continue
        t0 = time.time()
        try:
            result = runtime.synthesize(
                SamplingRequest(
                    text=text,
                    caption=caption,
                    no_ref=args.ref_wav is None,
                    ref_wav=args.ref_wav,
                    num_steps=args.num_steps,
                    seed=seed,
                    lora_adapter=args.lora_adapter,
                ),
                log_fn=None,
            )
            save_wav(str(out_wav), result.audio, result.sample_rate)
            ok, err = True, ""
        except Exception as e:  # noqa: BLE001
            ok, err = False, f"{type(e).__name__}: {e}"
            print(f"  ERROR: {err}", file=sys.stderr, flush=True)
        dt = time.time() - t0
        print(f"[{i}/{len(jobs)}] {'OK' if ok else 'FAIL'} {job_id} ({dt:.1f}s)", flush=True)
        results.append({
            "job_id": job_id, "ok": ok, "seconds": round(dt, 1),
            "text": text, "caption": caption, "wav": str(out_wav), "error": err,
        })
        with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            w.writeheader()
            w.writerows(results)

    n_ok = sum(1 for r in results if r["ok"])
    print(f"[eval] done: {n_ok}/{len(results)} OK, manifest: {manifest_path}", flush=True)
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"[eval] peak VRAM (torch allocated): {peak:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
