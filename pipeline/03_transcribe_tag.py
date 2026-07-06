# -*- coding: utf-8 -*-
"""Step 3: 各セグメントを文字起こし＋音響特徴抽出＋スタイルbucket自動判定。

- テキスト: faster-whisper large-v3 (int8_float16, 3070)
- 音響特徴: librosa (RMS / F0有声率 / スペクトル重心・平坦度 / ZCR)
- スタイルbucket: neutral / whisper / breathy / moan / climax をルールで付与
- 非言語(喘ぎ): whisper空 or 高no_speech_prob かつ 有声エネルギーあり
  → かな表記+絵文字を生成

Audio-LLM(Qwen2-Audio)によるリッチ記述は 03b_audio_llm.py で上乗せ（実現性ゲート付き）。

usage: uv run --no-sync python pipeline/03_transcribe_tag.py
"""

import argparse
import json

import librosa
import numpy as np

from common import SEGMENTS_JSONL

MOAN_KANA = ["あっ", "んっ", "はぁっ", "んんっ", "ぁ"]


def acoustic_features(wav_path):
    y, sr = librosa.load(wav_path, sr=24000, mono=True)
    if y.size == 0:
        return None
    rms = float(np.mean(librosa.feature.rms(y=y)))
    cent = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    flat = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    try:
        f0, voiced, _ = librosa.pyin(
            y, fmin=80, fmax=500, sr=sr, frame_length=1024
        )
        voiced_ratio = float(np.mean(voiced)) if voiced is not None else 0.0
        f0v = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        f0_mean = float(np.mean(f0v)) if f0v.size else 0.0
        f0_std = float(np.std(f0v)) if f0v.size else 0.0
    except Exception:
        voiced_ratio, f0_mean, f0_std = 0.0, 0.0, 0.0
    return {
        "rms": round(rms, 5), "centroid": round(cent, 1), "flatness": round(flat, 5),
        "zcr": round(zcr, 4), "voiced_ratio": round(voiced_ratio, 3),
        "f0_mean": round(f0_mean, 1), "f0_std": round(f0_std, 1),
    }


def classify_style(text, no_speech_prob, feat, seg_dur):
    """粗いルール分類。閾値はStep5レビューで校正する前提。"""
    has_text = bool(text and len(text.strip()) >= 2)
    energetic = feat["rms"] > 0.01
    breathy = feat["flatness"] > 0.02 or feat["centroid"] > 2600
    high_pitch_var = feat["f0_std"] > 45
    quiet = feat["rms"] < 0.02

    # 非言語(喘ぎ)判定
    if (not has_text or no_speech_prob > 0.6) and energetic:
        return "moan"
    if high_pitch_var and energetic and feat["f0_mean"] > 240:
        return "climax"
    if quiet and breathy:
        return "whisper"
    if breathy:
        return "breathy"
    return "neutral"


def synth_moan_text(seg_dur):
    n = max(2, min(6, int(seg_dur / 1.5)))
    # 決定的（乱数不使用）: 長さから語を選ぶ
    picks = [MOAN_KANA[i % len(MOAN_KANA)] for i in range(n)]
    return "…".join(picks) + "…♡"


def main():
    from faster_whisper import WhisperModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help=">0でスモークテスト（先頭N件のみ、書き戻さない）")
    args = ap.parse_args()

    segs = [json.loads(l) for l in open(SEGMENTS_JSONL, encoding="utf-8")]
    if args.limit:
        segs = segs[: args.limit]
    print(f"[transcribe] {len(segs)} segments (limit={args.limit})", flush=True)

    model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
    out = []
    from collections import Counter
    bucket_ct = Counter()
    for i, s in enumerate(segs, 1):
        feat = acoustic_features(s["wav"])
        if feat is None:
            continue
        seg_iter, info = model.transcribe(
            s["wav"], language="ja", vad_filter=False, beam_size=5,
        )
        parts, nsp = [], []
        for seg in seg_iter:
            parts.append(seg.text)
            nsp.append(seg.no_speech_prob)
        text = "".join(parts).strip()
        no_speech = float(np.mean(nsp)) if nsp else 1.0

        style = classify_style(text, no_speech, feat, s["dur"])
        if style == "moan" and (not text or len(text) < 2):
            text = synth_moan_text(s["dur"])

        rec = dict(s)
        rec.update({
            "text": text, "no_speech_prob": round(no_speech, 3),
            "style_bucket": style, "feat": feat,
        })
        out.append(rec)
        bucket_ct[style] += 1
        if i % 25 == 0 or i == len(segs):
            print(f"[{i}/{len(segs)}] buckets={dict(bucket_ct)}", flush=True)

    if args.limit:
        print("[transcribe] SMOKE (not writing). samples:", flush=True)
        for r in out[:8]:
            print(f"  [{r['style_bucket']}] nsp={r['no_speech_prob']} rms={r['feat']['rms']} "
                  f"f0={r['feat']['f0_mean']}±{r['feat']['f0_std']} :: {r['text'][:40]}", flush=True)
        return
    with open(SEGMENTS_JSONL, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[transcribe] done. buckets={dict(bucket_ct)} -> {SEGMENTS_JSONL}", flush=True)


if __name__ == "__main__":
    main()
