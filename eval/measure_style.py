# -*- coding: utf-8 -*-
"""スタイル制御の客観評価: キャプション別に音響特徴(rms/centroid/f0)を集計し、
ベースとLoRAで「キャプションによる音の振り分けの強さ」を比較する。

狙い: LoRAがキャプションに応じて音響を強く変える(=スタイル制御が乗った)なら、
キャプション間の特徴量の分散がベースより大きくなるはず。
"""

import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = Path(__file__).parent
MATRIX = json.loads((HERE / "eval_matrix.json").read_text(encoding="utf-8"))
CAPS = list(MATRIX["captions"].keys())
SENTS = list(MATRIX["sentences"].keys())


def feats(wav):
    y, sr = librosa.load(str(wav), sr=24000, mono=True)
    if y.size == 0:
        return None
    rms = float(np.mean(librosa.feature.rms(y=y)))
    cent = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    try:
        f0, _, _ = librosa.pyin(y, fmin=80, fmax=500, sr=sr, frame_length=1024)
        f0v = f0[~np.isnan(f0)] if f0 is not None else np.array([])
        f0_mean = float(np.mean(f0v)) if f0v.size else 0.0
        f0_std = float(np.std(f0v)) if f0v.size else 0.0
    except Exception:
        f0_mean = f0_std = 0.0
    return {"rms": rms, "centroid": cent, "f0_mean": f0_mean, "f0_std": f0_std}


def main():
    for tag in ["baseline", "lora_r16"]:
        d = HERE / "outputs" / tag
        # caption -> list of feature dicts (over sentences)
        per_cap = {c: [] for c in CAPS}
        for c in CAPS:
            for s in SENTS:
                w = d / f"{c}__{s}.wav"
                if w.exists():
                    f = feats(w)
                    if f:
                        per_cap[c].append(f)
        print(f"\n===== {tag} =====")
        print(f"{'caption':<14}{'rms':>8}{'centroid':>10}{'f0_mean':>9}{'f0_std':>8}")
        cap_means = {}
        for c in CAPS:
            arr = per_cap[c]
            if not arr:
                continue
            m = {k: float(np.mean([a[k] for a in arr])) for k in ("rms", "centroid", "f0_mean", "f0_std")}
            cap_means[c] = m
            print(f"{c:<14}{m['rms']:>8.4f}{m['centroid']:>10.0f}{m['f0_mean']:>9.1f}{m['f0_std']:>8.1f}")
        # キャプション間の分散(制御の強さ)
        for k in ("rms", "centroid", "f0_std"):
            vals = [cap_means[c][k] for c in cap_means]
            spread = float(np.std(vals))
            print(f"  spread({k}) across captions = {spread:.4f}")


if __name__ == "__main__":
    main()
