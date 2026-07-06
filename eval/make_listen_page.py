# -*- coding: utf-8 -*-
"""聴き比べHTML生成（ディスク直スキャン版）。manifest.csvに依存しない。

usage: python make_listen_page.py --tag baseline [--tag lora_r16 ...] [--out ab.html]
複数タグは同一セルに縦に並べてA/B比較。
"""

import argparse
import html
import json
from pathlib import Path

HERE = Path(__file__).parent
MATRIX = json.loads((HERE / "eval_matrix.json").read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", action="append", required=True)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    caps = list(MATRIX["captions"].keys())
    sents = MATRIX["sentences"]
    probes = MATRIX["emoji_probe"]["emojis"]

    def audio_cell(rel_name):
        cells = []
        for tag in args.tag:
            wav = HERE / "outputs" / tag / rel_name
            label = f"<span class='tag'>{html.escape(tag)}</span>" if len(args.tag) > 1 else ""
            if wav.exists():
                src = f"outputs/{tag}/{rel_name}"
                cells.append(
                    f"<div>{label}<audio controls preload='metadata' src='{html.escape(src)}'></audio></div>"
                )
            else:
                cells.append(f"<div class='miss'>{html.escape(tag)}: なし</div>")
        return "".join(cells)

    rows_html = []
    for sid, text in sents.items():
        tds = [f"<th class='sent'>{html.escape(sid)}<br><small>{html.escape(text)}</small></th>"]
        for c in caps:
            tds.append(f"<td>{audio_cell(f'{c}__{sid}.wav')}</td>")
        rows_html.append(f"<tr>{''.join(tds)}</tr>")

    cap_heads = "".join(
        f"<th>{html.escape(c)}<br><small>{html.escape(MATRIX['captions'][c])}</small></th>"
        for c in caps
    )

    probe_rows = []
    for k, e in enumerate(probes, 1):
        text = MATRIX["emoji_probe"]["carrier"].replace("{E}", e)
        probe_rows.append(
            f"<tr><th class='sent'>{html.escape(e)}<br><small>{html.escape(text)}</small></th>"
            f"<td>{audio_cell(f'probe{k:02d}_{e}.wav')}</td></tr>"
        )

    page = f"""<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>
<title>Irodori-TTS 評価: {html.escape(' vs '.join(args.tag))}</title>
<style>
body{{font-family:sans-serif;margin:16px}} table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:6px;vertical-align:top}} th{{background:#f5f5f5}}
th.sent{{text-align:left;max-width:280px}} small{{color:#666;font-weight:normal}}
audio{{width:230px;display:block}} .tag{{font-size:11px;color:#06c}} .miss{{color:#c00;font-size:12px}}
#speedbar{{position:sticky;top:0;background:#fff;padding:8px;border-bottom:2px solid #ddd;z-index:10}}
#speedbar button{{margin-right:6px;padding:4px 12px;cursor:pointer}}
#speedbar button.active{{background:#06c;color:#fff;border-color:#06c}}
</style></head><body>
<div id='speedbar'>再生速度:
<button data-r='0.75'>0.75x</button><button data-r='1' class='active'>1x</button>
<button data-r='1.25'>1.25x</button><button data-r='1.5'>1.5x</button><button data-r='2'>2x</button>
</div>
<script>
document.getElementById('speedbar').addEventListener('click', e => {{
  const r = e.target.dataset.r; if(!r) return;
  document.querySelectorAll('audio').forEach(a => {{ a.defaultPlaybackRate = +r; a.playbackRate = +r; }});
  document.querySelectorAll('#speedbar button').forEach(b => b.classList.toggle('active', b===e.target));
}});
// 新しく再生されたaudioにも速度を適用
document.addEventListener('play', e => {{
  const r = +document.querySelector('#speedbar button.active').dataset.r;
  if (e.target.tagName==='AUDIO') e.target.playbackRate = r;
}}, true);
</script>
<h1>評価: {html.escape(' vs '.join(args.tag))}</h1>
<h2>キャプション × セリフ マトリクス</h2>
<table><tr><th></th>{cap_heads}</tr>{''.join(rows_html)}</table>
<h2>絵文字プローブ（cap1_neutral固定）</h2>
<table>{''.join(probe_rows)}</table>
</body></html>"""

    out = Path(args.out) if args.out else HERE / f"listen_{'_vs_'.join(args.tag)}.html"
    if not out.is_absolute():
        out = HERE / out
    out.write_text(page, encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
