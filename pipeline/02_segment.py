# -*- coding: utf-8 -*-
"""Step 2: エネルギーベース分割（librosa.effects.split）で有音区間を抽出 →
4〜20秒セグメントへ整形。

【設計判断】silero-VADは通常発話で訓練されており、囁き・喘ぎ・吐息を"発話"と
検出できず丸ごと落とす（実測: rms=0.086の587秒ファイルが最低閾値でも12秒しか拾えない）。
本PoCは喘ぎ/吐息こそ主対象なので、"有音エネルギー"を区間とみなすエネルギーベースに切替。
純BGM/無音はエネルギー床＋Step3の音響特徴/Whisperで後段除去する。

usage: uv run --no-sync python pipeline/02_segment.py
"""

import json

import librosa
import numpy as np
import soundfile as sf

from common import RAW_WAV, SEG_WAV, SEGMENTS_JSONL, source_id  # noqa: F401

SR = 48000
MIN_SEC = 2.5
MAX_SEC = 20.0
TOP_DB = 32          # ピークからこのdB下を無音とみなす（loudnorm後の床）
MERGE_GAP_SEC = 1.2  # この間隔以内の有音塊は結合（短い喘ぎを1セグメントに束ねる）


def non_silent_intervals(y, sr):
    """librosaで有音区間 [(start_s, end_s), ...] を返す。"""
    ints = librosa.effects.split(y, top_db=TOP_DB, frame_length=2048, hop_length=512)
    return [(a / sr, b / sr) for a, b in ints]


def merge_and_split(intervals, min_len, max_len, gap):
    merged = []
    cs = ce = None
    for s, e in intervals:
        if cs is None:
            cs, ce = s, e
        elif s - ce <= gap and (e - cs) <= max_len:
            ce = e
        else:
            merged.append((cs, ce))
            cs, ce = s, e
    if cs is not None:
        merged.append((cs, ce))

    out = []
    for s, e in merged:
        dur = e - s
        if dur <= max_len:
            if dur >= min_len:
                out.append((s, e))
        else:
            n = int(dur // max_len) + 1
            step = dur / n
            for k in range(n):
                a, b = s + k * step, s + (k + 1) * step
                if b - a >= min_len:
                    out.append((a, b))
    return out


def main():
    wavs = sorted(RAW_WAV.glob("*.wav"))
    print(f"[segment] {len(wavs)} normalized files (energy-based)", flush=True)
    records = []
    for i, wav_path in enumerate(wavs, 1):
        speaker = wav_path.stem
        y, sr = librosa.load(str(wav_path), sr=SR, mono=True)
        ints = non_silent_intervals(y, sr)
        segs = merge_and_split(ints, MIN_SEC, MAX_SEC, MERGE_GAP_SEC)
        for j, (s, e) in enumerate(segs):
            a, b = int(s * sr), int(e * sr)
            clip = y[a:b]
            seg_id = f"{speaker}__{j:04d}"
            out_wav = SEG_WAV / f"{seg_id}.wav"
            sf.write(str(out_wav), clip, sr, subtype="PCM_16")
            records.append({
                "seg_id": seg_id, "speaker_id": speaker, "wav": str(out_wav),
                "src": wav_path.name, "start": round(s, 2), "end": round(e, 2),
                "dur": round(e - s, 2),
            })
        tot = sum(e - s for s, e in segs)
        print(f"[{i}/{len(wavs)}] {speaker}: {len(segs)} segs / {tot/60:.1f}min", flush=True)

    with open(SEGMENTS_JSONL, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    total = sum(r["dur"] for r in records)
    print(f"[segment] {len(records)} segments, {total/60:.1f} min effective -> {SEGMENTS_JSONL}", flush=True)


if __name__ == "__main__":
    main()
