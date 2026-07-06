# -*- coding: utf-8 -*-
"""Phase 1 パイプライン共通定義。パスとソースファイルのキュレーション。"""

import os
import sys
from pathlib import Path

# 出力を常にUTF-8に（Windows cp932対策）
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# プロジェクトルートは __file__ 基準で導出（フォルダ移動しても壊れない）。
# pipeline/ の1つ上がプロジェクトルート。
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "Irodori-TTS"
# 学習素材の置き場所。環境変数 TTS_POC_SOURCE_DIR で上書き可能（既定はプロジェクト内 source_audio/）。
# ライセンス上利用可能な自分の音声データを配置すること。
SRC_DIR = Path(os.environ.get("TTS_POC_SOURCE_DIR", str(ROOT / "source_audio")))

# FFmpeg bin を PATH に注入（torchcodec のDLL探索 & subprocess ffmpeg 用）。
# torchcodec は FFmpeg 8 の *共有* DLL(avcodec-62等)を要求。winget版は静的(DLL無し)
# だったため、BtbN の n8.1 shared build を同梱。新シェルにPATH未反映でも自己完結。
FFMPEG_BIN = ROOT / "ffmpeg-shared" / "ffmpeg-n8.1-latest-win64-gpl-shared-8.1" / "bin"
if FFMPEG_BIN.is_dir() and str(FFMPEG_BIN) not in os.environ.get("PATH", ""):
    os.environ["PATH"] = str(FFMPEG_BIN) + os.pathsep + os.environ.get("PATH", "")
    # Python 3.8+ のDLL探索は PATH と別。torchcodec の依存DLL探索に明示追加。
    try:
        os.add_dll_directory(str(FFMPEG_BIN))
    except (OSError, AttributeError):
        pass
FFMPEG_EXE = str(FFMPEG_BIN / "ffmpeg.exe")

DATA = ROOT / "data"
RAW_WAV = DATA / "raw_wav"        # Step1: 48k mono 正規化済み
SEG_WAV = DATA / "segments"       # Step2: セグメント wav
DATASET = DATA / "dataset"        # Step6: HF audiofolder
LATENTS = DATA / "latents"        # Step6: DACVAE 潜在
SEGMENTS_JSONL = DATA / "segments.jsonl"
REVIEW_CSV = DATA / "review_corrections.csv"
MANIFEST = DATA / "train_manifest.jsonl"

for d in (DATA, RAW_WAV, SEG_WAV, DATASET, LATENTS):
    d.mkdir(parents=True, exist_ok=True)

# --- ソースキュレーション ---
# 重複ファイル・低品質(低サンプルレート等)ファイルはここに列挙して除外する。
# 例: {"duplicate_take (1).mp3", "low_quality_16k.mp3"}
EXCLUDE_FILENAMES = set()

SPEAKER_ID_PREFIX = os.environ.get("TTS_POC_SPEAKER_PREFIX", "spk")


def curated_sources():
    """処理対象の mp3 パスをソート済みで返す（除外適用後）。"""
    files = sorted(SRC_DIR.glob("*.mp3"))
    return [f for f in files if f.name not in EXCLUDE_FILENAMES]


def source_id(mp3_path: Path) -> str:
    """ファイル名から speaker_id を作る。例 001.mp3 -> spk_001"""
    return f"{SPEAKER_ID_PREFIX}_" + mp3_path.stem.replace(" ", "_")
