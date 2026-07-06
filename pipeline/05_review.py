# -*- coding: utf-8 -*-
"""Step 5: 人手スポットチェック用HTMLを生成。各bucketから代表N件を聴けるようにし、
テキスト/bucketの自動判定を確認・修正できる形にする（修正はreview_corrections.csvへ手入力）。

usage: uv run --no-sync python pipeline/05_review.py [--per-bucket 30]
"""

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path

from common import DATA, REVIEW_CSV, SEGMENTS_JSONL

BUCKETS = ["neutral", "whisper", "breathy", "moan", "climax"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bucket", type=int, default=30)
    args = ap.parse_args()

    segs = [json.loads(l) for l in open(SEGMENTS_JSONL, encoding="utf-8")]
    by_bucket = defaultdict(list)
    for s in segs:
        by_bucket[s.get("style_bucket", "neutral")].append(s)

    rows = []
    stats = []
    for b in BUCKETS:
        items = by_bucket.get(b, [])
        stats.append(f"{b}: {len(items)}")
        for s in items[: args.per_bucket]:
            wav = Path(s["wav"]).as_posix()
            feat = s.get("feat", {})
            rows.append(
                f"<tr><td>{html.escape(s['seg_id'])}</td>"
                f"<td><audio controls preload='none' src='file:///{html.escape(wav)}'></audio></td>"
                f"<td><b>{b}</b></td>"
                f"<td>{html.escape(s.get('text_final', s.get('text','')))}</td>"
                f"<td><small>rms={feat.get('rms')} cent={feat.get('centroid')} "
                f"flat={feat.get('flatness')} f0={feat.get('f0_mean')}±{feat.get('f0_std')} "
                f"nsp={s.get('no_speech_prob')}</small></td>"
                f"<td><small>{html.escape(s.get('caption',[''])[0])}</small></td></tr>"
            )

    page = f"""<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>
<title>Step5 レビュー</title>
<style>body{{font-family:sans-serif;margin:12px}} table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #ccc;padding:4px;vertical-align:top}} audio{{width:200px}}</style></head><body>
<h2>スタイル自動判定レビュー</h2>
<p>bucket件数: {' / '.join(stats)}（計{len(segs)}）</p>
<p>判定が違うものだけ <code>{REVIEW_CSV.name}</code> に <code>seg_id,correct_bucket,correct_text</code> で追記してください。</p>
<table><tr><th>seg_id</th><th>音声</th><th>判定</th><th>テキスト</th><th>音響特徴</th><th>caption例</th></tr>
{''.join(rows)}
</table></body></html>"""

    out = DATA / "review.html"
    out.write_text(page, encoding="utf-8")
    if not REVIEW_CSV.exists():
        REVIEW_CSV.write_text("seg_id,correct_bucket,correct_text\n", encoding="utf-8")
    print(f"[review] buckets: {' / '.join(stats)}")
    print(f"[review] -> {out}")
    print(f"[review] corrections file: {REVIEW_CSV}")


if __name__ == "__main__":
    main()
