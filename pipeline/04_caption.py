# -*- coding: utf-8 -*-
"""Step 4: style_bucket → 日本語キャプション（表現ゆらぎ2〜3本のリスト）を生成し、
テキストへ絵文字を付与。segments.jsonl に caption / text_final を書き戻す。

usage:
  uv run --no-sync python pipeline/04_caption.py            # confirmed絵文字のみ
  uv run --no-sync python pipeline/04_caption.py --use-probational-emoji
"""

import argparse
import json

from captioning import apply_emoji, make_captions
from common import SEGMENTS_JSONL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-probational-emoji", action="store_true")
    args = ap.parse_args()

    segs = [json.loads(l) for l in open(SEGMENTS_JSONL, encoding="utf-8")]
    for s in segs:
        bucket = s.get("style_bucket", "neutral")
        s["caption"] = make_captions(s["speaker_id"], bucket)
        s["text_final"] = apply_emoji(s.get("text", ""), bucket, args.use_probational_emoji)

    with open(SEGMENTS_JSONL, "w", encoding="utf-8") as f:
        for s in segs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # サンプル表示
    print(f"[caption] {len(segs)} segments captioned (probational_emoji={args.use_probational_emoji})")
    for s in segs[:3]:
        print("  bucket:", s["style_bucket"])
        print("  text  :", s["text_final"])
        print("  cap[0]:", s["caption"][0])
    print(f"-> {SEGMENTS_JSONL}")


if __name__ == "__main__":
    main()
