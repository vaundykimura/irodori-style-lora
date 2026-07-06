# -*- coding: utf-8 -*-
"""Step 6: レビュー修正を反映 → 非言語30%上限クランプ → metadata.jsonl 出力 →
prepare_manifest.py を呼んで DACVAE 潜在化 + train_manifest.jsonl 生成。

usage:
  uv run --no-sync python pipeline/06_build_manifest.py [--use-probational-emoji]
"""

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter

from captioning import apply_emoji, make_captions
from common import DATA, LATENTS, MANIFEST, REPO, REVIEW_CSV, SEGMENTS_JSONL

METADATA = DATA / "metadata.jsonl"
MOAN_CAP_RATIO = 0.30


def load_corrections():
    corr = {}
    if REVIEW_CSV.exists():
        with open(REVIEW_CSV, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                sid = (row.get("seg_id") or "").strip()
                if sid:
                    corr[sid] = {
                        "bucket": (row.get("correct_bucket") or "").strip() or None,
                        "text": (row.get("correct_text") or "").strip() or None,
                    }
    return corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-probational-emoji", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="metadata.jsonlまで作り潜在化はしない")
    args = ap.parse_args()

    segs = [json.loads(l) for l in open(SEGMENTS_JSONL, encoding="utf-8")]
    corr = load_corrections()

    # レビュー修正を反映（bucket変更時はキャプション再生成）
    n_fixed = 0
    for s in segs:
        c = corr.get(s["seg_id"])
        if not c:
            continue
        n_fixed += 1
        if c["bucket"]:
            s["style_bucket"] = c["bucket"]
            s["caption"] = make_captions(s["speaker_id"], c["bucket"])
        if c["text"]:
            s["text"] = c["text"]
        s["text_final"] = apply_emoji(s.get("text", ""), s["style_bucket"], args.use_probational_emoji)

    # 非言語(moan)30%上限クランプ。超過分はエネルギー低い順に落とす（弱い喘ぎから）
    moans = [s for s in segs if s["style_bucket"] == "moan"]
    others = [s for s in segs if s["style_bucket"] != "moan"]
    max_moans = int(len(segs) * MOAN_CAP_RATIO)
    dropped = 0
    if len(moans) > max_moans:
        moans.sort(key=lambda s: s.get("feat", {}).get("rms", 0), reverse=True)
        dropped = len(moans) - max_moans
        moans = moans[:max_moans]
    kept = others + moans

    # metadata.jsonl（prepare_manifest の json ローダ用）
    with open(METADATA, "w", encoding="utf-8") as f:
        for s in kept:
            f.write(json.dumps({
                "audio": s["wav"],
                "text": s.get("text_final") or s.get("text", ""),
                "caption": s["caption"][0],   # PoCは単一caption（listは学習時機能・別途）
                "speaker": s["speaker_id"],
                "seg_id": s["seg_id"],
                "style_bucket": s["style_bucket"],
            }, ensure_ascii=False) + "\n")

    ct = Counter(s["style_bucket"] for s in kept)
    print(f"[build] corrections={n_fixed}, moan dropped={dropped}")
    print(f"[build] kept {len(kept)} segments, buckets={dict(ct)}")
    print(f"[build] metadata -> {METADATA}")
    if args.dry_run:
        return

    cmd = [
        "uv", "run", "--no-sync", "python", "prepare_manifest.py",
        "--dataset", "json",
        "--data-files", str(METADATA),
        "--split", "train",
        "--audio-column", "audio",
        "--text-column", "text",
        "--caption-column", "caption",
        "--speaker-column", "speaker",
        "--output-manifest", str(MANIFEST),
        "--latent-dir", str(LATENTS),
        "--device", "cuda",
    ]
    print(f"[build] running prepare_manifest ...\n  {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=REPO)
    if r.returncode != 0:
        print("[build] prepare_manifest FAILED", file=sys.stderr)
        sys.exit(r.returncode)
    print(f"[build] done -> {MANIFEST}")


if __name__ == "__main__":
    main()
