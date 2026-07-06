# -*- coding: utf-8 -*-
"""Step 1: source mp3 → 48kHz/モノラル/WAV に正規化（loudnorm -16LUFS）。

除外・重複はcommon.curated_sources()で処理済み。
usage: uv run --no-sync python pipeline/01_normalize.py
"""

import subprocess

from common import FFMPEG_EXE, RAW_WAV, curated_sources, source_id


def main():
    srcs = curated_sources()
    print(f"[normalize] {len(srcs)} source files -> {RAW_WAV}", flush=True)
    for i, mp3 in enumerate(srcs, 1):
        out = RAW_WAV / f"{source_id(mp3)}.wav"
        if out.exists():
            print(f"[{i}/{len(srcs)}] skip {out.name}", flush=True)
            continue
        cmd = [
            FFMPEG_EXE, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(mp3),
            "-ac", "1",                 # mono
            "-ar", "48000",             # 48kHz
            "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-c:a", "pcm_s16le",
            str(out),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        ok = r.returncode == 0 and out.exists()
        print(f"[{i}/{len(srcs)}] {'OK' if ok else 'FAIL'} {mp3.name} -> {out.name}", flush=True)
        if not ok:
            print(r.stderr[-800:], flush=True)
    print("[normalize] done", flush=True)


if __name__ == "__main__":
    main()
