# irodori-style-lora — Japanese NSFW Voice Style Control PoC (Irodori-TTS + LoRA)

[Irodori-TTS](https://github.com/Aratako/Irodori-TTS)（MIT・Flow Matching ベースの日本語TTS）の
VoiceDesign 系列をベースに、**日本語キャプションで声のスタイル（囁き・吐息・喘ぎ・興奮など）を
制御できるか**を検証した PoC 一式です。パイプライン設計・LoRA 学習・評価スクリプト・調整用 Gradio
アプリを含みます。

> **注意**: このリポジトリに学習データ・学習済み重み・生成音声は**含まれていません**（`.gitignore`
> で除外）。学習には自分がライセンス上利用可能な音声データを別途用意してください。

## セットアップ

```bash
# 1) 上流 Irodori-TTS を clone し Python 環境を作る
git clone https://github.com/Aratako/Irodori-TTS.git
cd Irodori-TTS && uv python pin 3.11 && uv sync --extra cu128
# 2) このリポジトリの configs/train_poc_vd_lora.yaml を Irodori-TTS/configs/ にコピー
# 3) FFmpeg8 の *共有* ビルド(shared)を ../ffmpeg-shared/ に展開（torchcodec用）
#    https://github.com/BtbN/FFmpeg-Builds → ffmpeg-n8.1-latest-win64-gpl-shared-8.1.zip
# 4) pipeline/ eval/ を Irodori-TTS の隣に置く
# 5) 学習素材(mp3)を ./source_audio/ に配置（環境変数 TTS_POC_SOURCE_DIR で変更可）
```

## 使い方（調整アプリ）

```bash
cd Irodori-TTS && uv run --no-sync python ../eval/app.py
```
ブラウザで `http://127.0.0.1:7860` を開く。
- スタイル（囁き/吐息/喘ぎ/興奮）・話速・Base/LoRA を変えて即生成
- 声ガチャ×4 でランダム seed 生成 → 良い声の seed を固定して再現
- 保存ボタンで気に入った音声を `~/tts-poc-output/`（環境変数 `TTS_POC_SAVE_DIR` で変更可）に保存

## フォルダ構成

```
irodori-style-lora/
├ README.md
├ configs/train_poc_vd_lora.yaml   PoC用 LoRA config
├ Irodori-TTS/    上流コード＋.venv（各自clone、gitignore対象）
├ ffmpeg-shared/  同梱FFmpeg8共有ビルド（torchcodec用、gitignore対象）
├ pipeline/       データ前処理スクリプト（01〜06）
│   ├ common.py            パス・FFmpeg注入（ROOTは自動導出＝プロジェクトを移動しても動く）
│   ├ 01_normalize.py      mp3→48kモノWAV正規化
│   ├ 02_segment.py        エネルギーベース分割（※後述: VADは不向き）
│   ├ 03_transcribe_tag.py Whisper文字起こし＋音響特徴抽出
│   ├ 03b_reclassify.py    話者内相対分布でスタイル再分類
│   ├ 04_caption.py        キャプション生成
│   ├ 05_review.py         人手レビュー用HTML生成
│   ├ 06_build_manifest.py DACVAE潜在化＋学習マニフェスト生成
│   ├ caption_vocab.yaml / emoji_rules.yaml   スタイル語彙・絵文字ルール
├ eval/
│   ├ app.py               調整アプリ（Gradio）本体
│   ├ run_eval.py          評価マトリクス生成（ベース/LoRA共通）
│   ├ measure_cer.py       明瞭度(CER)測定
│   ├ measure_style.py     キャプション別スタイル分離度測定
│   ├ make_listen_page.py  A/B聴き比べHTML生成
│   └ eval_matrix.json     固定評価セット
└ data/           学習データ・LoRA重み（gitignore対象、各自生成）
```

## データパイプライン

素材(mp3) → 正規化 → セグメント分割 → 文字起こし＋スタイル分類 → キャプション生成 →
人手レビュー(任意) → DACVAE潜在化＋マニフェスト生成、の6ステップ。

```bash
cd Irodori-TTS
uv run --no-sync python ../pipeline/01_normalize.py
uv run --no-sync python ../pipeline/02_segment.py
uv run --no-sync python ../pipeline/03_transcribe_tag.py
uv run --no-sync python ../pipeline/03b_reclassify.py
uv run --no-sync python ../pipeline/04_caption.py
uv run --no-sync python ../pipeline/06_build_manifest.py
```

**設計上の注意点（実証済み）**:
- **NSFW寄りの音声にsilero-VAD等の発話区間検出は不向き**。VADは通常発話で訓練されているため、
  囁き・喘ぎ・吐息を「発話」と認識できず区間ごと欠落することがある（実測: 音量は十分あるファイルが
  VAD最低閾値でも大半を検出できなかった）。本リポジトリはエネルギーベース分割
  （`librosa.effects.split`）を採用している。
- **Whisperは喘ぎ・非言語音声を誤認識しやすい**（無関係な単語に変換されることがある）。
  非言語区間はテキストをかな表記＋絵文字にヒューリスティック生成する処理を`03b`に実装。
- クローズドマイクのASMR系音声は音響的に均質なため、絶対閾値によるスタイル分類は機能しにくい。
  話者内の相対分布（percentile）で判定する方式に切り替えた（`03b_reclassify.py`）。

## LoRA学習

```bash
cd Irodori-TTS
CKPT=$(uv run --no-sync python -c "from huggingface_hub import hf_hub_download as d; print(d('Aratako/Irodori-TTS-600M-v3-VoiceDesign','model.safetensors'))")
uv run --no-sync python train.py --config configs/train_poc_vd_lora.yaml \
  --manifest ../data/train_manifest.jsonl --init-checkpoint "$CKPT" \
  --output-dir ../data/lora_run1 --batch-size 2 --num-workers 2 --device cuda
```
RTX 3070 (8GB) で batch_size=2 + gradient_checkpointing により動作可能（2500 step ≒ 1.5〜2時間）。
学習後は `data/lora_runN/checkpoint_best_val_loss_*` のうち val loss 最小のものを採用する。

## 評価

```bash
cd Irodori-TTS
uv run --no-sync python ../eval/run_eval.py --tag baseline
uv run --no-sync python ../eval/run_eval.py --tag lora_run1 --lora-adapter <adapter_dir>
uv run --no-sync python ../eval/measure_cer.py
uv run --no-sync python ../eval/measure_style.py
```

## PoCで得られた知見

- キャプションによるスタイル制御はLoRA適用後に定性的な効果が確認できた（囁き・吐息・喘ぎで
  声質・話速・エネルギーが変化）。ただし今回の学習データ配分ではスタイル間の分離度がまだ弱く、
  ラベルの偏りが原因と推測される。
- **学習素材の声質的特徴（トーンの高さ・話速など）は生成結果に強く転写される**。
  ベースモデルの声質から狙った方向に寄せたい場合、その方向性を持つ学習データを用意する必要がある。
- 明瞭度（Whisperで再文字起こしした際のCER）は学習前後で大きな劣化は見られなかった。

## 環境メモ

- Python 3.11（uv管理）/ torch 2.10 cu128 / RTX 3070 8GB で動作確認
- FFmpeg は共有ビルド(shared build)が必要（`torchcodec`が動的リンクを要求するため、静的ビルドでは不可）。
  `common.py` が起動時にPATH/DLL探索へ自動注入する。
- プロジェクトフォルダを移動しても `pipeline/common.py` の `ROOT` は `__file__` 基準で自動追従する。

## ライセンス

コード: MIT（ベースの Irodori-TTS 本体は別リポジトリ・別ライセンス条件に従うこと）。
学習データ・学習済み重みは含まれない。
