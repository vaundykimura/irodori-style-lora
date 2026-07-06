# -*- coding: utf-8 -*-
"""Step 3b: フル特徴が出た後、分布ベースでスタイルbucketを再分類。

【なぜ】クローズドマイクASMRは全体が息っぽく高域が強いので、絶対閾値では
全部breathy/climaxに偏る（スモークで実証）。→ 判定を次の2軸に作り直す:
  1. 非言語(moan/climax)は Whisper の no_speech_prob を主信号に
  2. 有言スタイル(neutral/whisper/breathy)は「話者内の相対位置」(percentile)で

これは無料・即時。Audio-LLM(15GB)を入れるかは、この結果の分離度を見て判断する。

usage: uv run --no-sync python pipeline/03b_reclassify.py [--report]
"""

import argparse
import json
import random
from collections import Counter, defaultdict

import numpy as np

from common import SEGMENTS_JSONL

MOAN_KANA = ["あっ", "んっ", "はぁっ", "んんっ", "ぁあっ", "ぁ"]


def synth_moan_text(seg_id, seg_dur):
    """非言語クリップ用の喘ぎかな表記を決定的に生成（Whisper幻覚テキストの置換用）。"""
    rng = random.Random(seg_id)
    n = max(2, min(6, int((seg_dur or 3) / 1.5)))
    picks = [rng.choice(MOAN_KANA) for _ in range(n)]
    return "…".join(picks) + "…♡"


def pct_rank(value, arr):
    if len(arr) < 2:
        return 0.5
    return float((np.asarray(arr) < value).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="分類のみ表示（書き戻さない）")
    args = ap.parse_args()

    segs = [json.loads(l) for l in open(SEGMENTS_JSONL, encoding="utf-8")]

    # 話者ごとの特徴分布を集計（相対判定用）
    by_spk = defaultdict(lambda: defaultdict(list))
    for s in segs:
        f = s.get("feat") or {}
        for k in ("rms", "centroid", "f0_std", "flatness"):
            if f.get(k) is not None:
                by_spk[s["speaker_id"]][k].append(f[k])

    ct = Counter()
    for s in segs:
        f = s.get("feat") or {}
        spk = s["speaker_id"]
        text = (s.get("text") or "").strip()
        nsp = float(s.get("no_speech_prob", 1.0))
        has_text = len(text) >= 3 and not _is_only_kana_moan(text)

        rms_p = pct_rank(f.get("rms", 0), by_spk[spk]["rms"])
        f0std_p = pct_rank(f.get("f0_std", 0), by_spk[spk]["f0_std"])
        cent_p = pct_rank(f.get("centroid", 0), by_spk[spk]["centroid"])

        # 1) 非言語判定: テキストの有無が主信号。
        #    このASMRデータではno_speech_probが不安定（はっきり喋ってもnsp≈0.9）なので、
        #    コヒーレントな文は必ず有言扱い。nspは「短文かつ極端に高い」時のみ補助的に使う。
        non_verbal = (not has_text) or (nsp >= 0.85 and len(text) < 10)
        if non_verbal:
            # 高エネルギー×高ピッチ変動 = climax、それ以外 = moan
            if rms_p >= 0.7 and f0std_p >= 0.7:
                style = "climax"
            else:
                style = "moan"
            # Whisper幻覚テキスト対策: 既にかな喘ぎでなければ合成喘ぎに置換
            if not _is_only_kana_moan(text):
                s["text"] = synth_moan_text(s["seg_id"], s.get("dur"))
        else:
            # 2) 有言スタイル（話者内相対）
            if rms_p <= 0.30:
                style = "whisper"          # 話者内で静かめ = 囁き
            elif f0std_p >= 0.75 and rms_p >= 0.6:
                style = "climax"           # 喋りつつ強く高ぶり
            elif cent_p >= 0.6 or rms_p >= 0.55:
                style = "breathy"          # 息多め・張りあり
            else:
                style = "neutral"
        s["style_bucket"] = style
        ct[style] += 1

    print(f"[reclassify] buckets={dict(ct)} (total {len(segs)})")
    # 話者別の内訳も（偏り確認）
    if args.report:
        by = defaultdict(Counter)
        for s in segs:
            by[s["speaker_id"]][s["style_bucket"]] += 1
        for spk in sorted(by):
            print(f"  {spk}: {dict(by[spk])}")
        return

    with open(SEGMENTS_JSONL, "w", encoding="utf-8") as f:
        for s in segs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[reclassify] written -> {SEGMENTS_JSONL}")


def _is_only_kana_moan(text):
    """『あっ…んっ…♡』のような非言語かな表記だけか。"""
    stripped = text.replace("…", "").replace("♡", "").replace("、", "").replace("。", "").strip()
    moan_chars = set("あぁっんはぁやめだめぅうぃいっおぉえぇひゃゥんーっ〜～ッ")
    return len(stripped) > 0 and all(c in moan_chars for c in stripped)


if __name__ == "__main__":
    main()
