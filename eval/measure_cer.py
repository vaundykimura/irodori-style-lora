# -*- coding: utf-8 -*-
"""ベース vs LoRA の明瞭度(CER)を測定。合格基準: LoRAのCER劣化がベース比+10%以内。

各生成wavをWhisperで書き起こし、意図した原文とのCER(文字誤り率)を算出。
絵文字・かな喘ぎ・吐息セリフはCERが本質的に高いので、"クリーンな明瞭文"サブセットで主判定。
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "Irodori-TTS"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
MATRIX = json.loads((HERE / "eval_matrix.json").read_text(encoding="utf-8"))

# 明瞭度判定に使うクリーン文（絵文字/喘ぎ/吐息を含まない）
CLEAN_SENTENCES = {"s01_neutral", "s02_flirty", "s05_whisper", "s09_domestic"}


def normalize(t):
    t = unicodedata.normalize("NFKC", t)
    t = re.sub(r"[\s、。！？…♡、,.!?~〜ー]+", "", t)
    t = re.sub(r"[\U0001F000-\U0001FAFF☀-➿️‍]", "", t)  # emoji
    return t


def cer(ref, hyp):
    ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        return None
    # Levenshtein (char)
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev = cur
    return dp[n] / m


def main():
    from faster_whisper import WhisperModel
    model = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")

    tags = ["baseline", "lora_r16"]
    results = {}
    for tag in tags:
        out_dir = HERE / "outputs" / tag
        cers_all, cers_clean = [], []
        for cap_id in MATRIX["captions"]:
            for sent_id, ref in MATRIX["sentences"].items():
                jid = f"{cap_id}__{sent_id}"
                wav = out_dir / f"{jid}.wav"
                if not wav.exists():
                    continue
                segs, _ = model.transcribe(str(wav), language="ja", vad_filter=False)
                hyp = "".join(s.text for s in segs)
                c = cer(ref, hyp)
                if c is None:
                    continue
                cers_all.append(c)
                if sent_id in CLEAN_SENTENCES:
                    cers_clean.append(c)
        results[tag] = {
            "cer_all": sum(cers_all) / len(cers_all) if cers_all else None,
            "cer_clean": sum(cers_clean) / len(cers_clean) if cers_clean else None,
            "n_all": len(cers_all), "n_clean": len(cers_clean),
        }
        print(f"[{tag}] CER_clean={results[tag]['cer_clean']:.3f} "
              f"CER_all={results[tag]['cer_all']:.3f} (n_clean={len(cers_clean)})", flush=True)

    b, l = results["baseline"], results["lora_r16"]
    if b["cer_clean"] and l["cer_clean"]:
        delta = l["cer_clean"] - b["cer_clean"]
        rel = delta / b["cer_clean"] * 100
        print(f"\n=== 明瞭度判定（クリーン文）===")
        print(f"baseline CER_clean = {b['cer_clean']:.3f}")
        print(f"lora     CER_clean = {l['cer_clean']:.3f}")
        print(f"劣化 = {delta:+.3f} ({rel:+.1f}%)")
        print(f"合格基準(相対+10%以内): {'PASS' if rel <= 10 else 'FAIL'}")
    (HERE / "cer_result.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_manifest(path):
    import csv
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    main()
