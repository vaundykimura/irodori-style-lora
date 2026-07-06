# -*- coding: utf-8 -*-
"""キャプション/絵文字生成ロジック（04と06で共有）。"""

import random
from pathlib import Path

import yaml

HERE = Path(__file__).parent
VOCAB = yaml.safe_load((HERE / "caption_vocab.yaml").read_text(encoding="utf-8"))
EMOJI = yaml.safe_load((HERE / "emoji_rules.yaml").read_text(encoding="utf-8"))

N_VARIANTS = 3


def _rng(speaker_id, salt=""):
    return random.Random(f"{speaker_id}{salt}")


def make_captions(speaker_id, bucket):
    """話者ごとに安定した声質＋bucketフレーズで、表現ゆらぎ2〜3本のリストを返す。"""
    base_choices = VOCAB["speaker_base"]
    bucket_phrases = VOCAB["buckets"][bucket]
    ctx = VOCAB["context_suffix"]
    rng = _rng(speaker_id)
    base = base_choices[rng.randrange(len(base_choices))]  # 同一話者=同一声質
    caps, seen = [], set()
    for k in range(N_VARIANTS):
        phrase = bucket_phrases[k % len(bucket_phrases)]
        suffix = ctx[(rng.randrange(len(ctx)) if k else 0)]
        cap = (base + phrase + ("" if not suffix else suffix)).strip()
        if cap not in seen:
            seen.add(cap)
            caps.append(cap)
    return caps


def apply_emoji(text, bucket, use_probational):
    keys = EMOJI["bucket_emoji"].get(bucket, [])
    glyphs = []
    for k in keys:
        if k in EMOJI["confirmed"]:
            glyphs.append(EMOJI["confirmed"][k])
        elif use_probational and k in EMOJI["probational"]:
            glyphs.append(EMOJI["probational"][k])
    if not glyphs or not text:
        return text
    return text + glyphs[0]
