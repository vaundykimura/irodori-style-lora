# -*- coding: utf-8 -*-
"""NSFWスタイル制御 調整アプリ（Gradio）v2 — 声ガチャ対応。
声質（キャプション前半）×スタイル（後半）×話速×Base/LoRA をUIで調整。
「声ガチャ×4」でランダムseedの4連生成 → 気に入った声のseedを固定して再現。

起動: cd Irodori-TTS && uv run --no-sync python ../eval/app.py
ブラウザ: http://127.0.0.1:7860
"""

import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "Irodori-TTS"))

import gradio as gr
import numpy as np
import soundfile as sf
import torch

# 生成音声の永続保存先。環境変数 TTS_POC_SAVE_DIR で上書き可能（既定はホーム配下）。
SAVE_DIR = Path(os.environ.get("TTS_POC_SAVE_DIR", str(Path.home() / "tts-poc-output")))
SAVE_DIR.mkdir(parents=True, exist_ok=True)
from huggingface_hub import hf_hub_download
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
)

CKPT_REPO = "Aratako/Irodori-TTS-600M-v3-VoiceDesign"
LORA_DIR = str(
    Path(__file__).parent.parent
    / "data" / "lora_run1" / "checkpoint_best_val_loss_0002000_0.901229"
)

# 声質プリセット（キャプション前半＝誰の声か）
VOICES = {
    "かわいい少女（アニメ系）": "高く甘い、あどけなくて可愛らしい少女の声。アニメのヒロインのような声質。",
    "ろり系（舌足らず）": "舌足らずで幼さの残る、小動物みたいに可愛い高い声。",
    "元気アイドル系": "明るく元気でハキハキした、高めのアイドルのような声。",
    "お姉さん（大人）": "落ち着いた大人の女性の、やわらかく艶のある声。",
    "ハスキー色気系": "少しハスキーで色っぽい、大人びたお姉さんの声。",
}

# スタイルプリセット（キャプション後半＝どう喋るか）
STYLES = {
    "① neutral（通常）": "自然な距離感で穏やかに話している。",
    "② whisper（囁き）": "耳元でささやくように、息の多い小さな声で話している。密着した距離感。",
    "③ breathy（吐息交じり）": "吐息を多く含んだ艶っぽい調子で、恥じらいながら話している。",
    "④ moan（喘ぎ混じり）": "喘ぎ混じりに声を漏らしながら話している。声が上ずり、途切れがちで、快感を堪えている。",
    "⑤ aroused（興奮）": "強く興奮した様子で、呼吸が荒く、切羽詰まった甘い調子で話している。",
}
GACHA_N = 4

print("[app] loading runtime ...", flush=True)
_ckpt = hf_hub_download(repo_id=CKPT_REPO, filename="model.safetensors")
_device = "cuda" if torch.cuda.is_available() else "cpu"
RUNTIME = InferenceRuntime.from_key(
    RuntimeKey(
        checkpoint=_ckpt, model_device=_device, model_precision="bf16",
        codec_device=_device, codec_precision="bf16",
    )
)
print(f"[app] runtime ready on {_device}", flush=True)


def _gen(text, caption, use_lora, duration_scale, num_steps, seed):
    result = RUNTIME.synthesize(
        SamplingRequest(
            text=text.strip(),
            caption=caption.strip() or None,
            no_ref=True,
            num_steps=int(num_steps),
            duration_scale=float(duration_scale),
            seed=seed,
            lora_adapter=LORA_DIR if use_lora else None,
        ),
        log_fn=None,
    )
    audio = result.audio.detach().cpu().numpy().astype(np.float32)
    if audio.ndim > 1:
        audio = audio.squeeze()
    return (result.sample_rate, audio), result.used_seed, audio.shape[-1] / result.sample_rate


def synth_one(text, voice, style, use_lora, duration_scale, num_steps, seed_str):
    caption = (voice.strip() + style.strip())
    seed = int(seed_str) if seed_str.strip() else None
    (sr_audio), used_seed, dur = _gen(text, caption, use_lora, duration_scale, num_steps, seed)
    info = f"**seed: {used_seed}** ／ {'LoRA' if use_lora else 'ベース'} ／ 話速 {duration_scale} ／ {dur:.1f}s"
    return sr_audio, info


def _safe_name(text, maxlen=16):
    t = re.sub(r"[\\/:*?\"<>|\s]+", "", text)[:maxlen]
    return t or "audio"


def save_audio(audio, text):
    """out_audio コンポーネントの (sr, np.array) を SAVE_DIR へ永続保存。"""
    if audio is None:
        return "保存する音声がありません（先に生成してください）。"
    sr, data = audio
    ts = datetime.now().strftime("%m%d_%H%M%S")
    fname = f"{ts}_{_safe_name(text)}.wav"
    path = SAVE_DIR / fname
    sf.write(str(path), np.asarray(data), int(sr))
    return f"✅ 保存しました: {path}"


def save_gacha(text, *audios):
    saved = []
    ts = datetime.now().strftime("%m%d_%H%M%S")
    for i, a in enumerate(audios, 1):
        if a is None:
            continue
        sr, data = a
        path = SAVE_DIR / f"{ts}_gacha{i}_{_safe_name(text)}.wav"
        sf.write(str(path), np.asarray(data), int(sr))
        saved.append(path.name)
    return f"✅ {len(saved)}本保存: {SAVE_DIR}\n" + "／".join(saved) if saved else "保存する音声がありません。"


def synth_gacha(text, voice, style, use_lora, duration_scale, num_steps):
    caption = (voice.strip() + style.strip())
    outs, labels = [], []
    for _ in range(GACHA_N):
        seed = random.randint(0, 2**31 - 1)
        audio, used_seed, dur = _gen(text, caption, use_lora, duration_scale, num_steps, seed)
        outs.append(audio)
        labels.append(f"seed **{used_seed}**（{dur:.1f}s）")
    info = ("｜".join(labels)
            + "\n\n気に入った声があれば、そのseedを左の欄に入れて固定 → セリフやスタイルを変えても同じ声で出ます。")
    return (*outs, info)


with gr.Blocks(title="NSFW スタイル制御 調整アプリ v2") as demo:
    gr.Markdown("## NSFWスタイル制御 調整アプリ v2 — 声ガチャ対応\n"
                "**声＝声質キャプション＋seed**。ガチャで回して、良い声のseedを固定して再現。"
                "かわいい系を狙うなら LoRA OFF（ベースはアニメ声寄り）も試す価値あり。")
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="セリフ", value="ねえ、もっとこっちに来て。……そんなに見つめられたら、恥ずかしいよ。", lines=2)
            voice_preset = gr.Dropdown(label="声質プリセット", choices=list(VOICES.keys()), value="かわいい少女（アニメ系）")
            voice = gr.Textbox(label="声質キャプション（編集可）", value=VOICES["かわいい少女（アニメ系）"], lines=2)
            style_preset = gr.Dropdown(label="スタイルプリセット", choices=list(STYLES.keys()), value="③ breathy（吐息交じり）")
            style = gr.Textbox(label="スタイルキャプション（編集可）", value=STYLES["③ breathy（吐息交じり）"], lines=2)
            with gr.Row():
                use_lora = gr.Checkbox(label="LoRA(fine-tuned)を使う", value=True)
                duration_scale = gr.Slider(label="話速（小=速い）", minimum=0.5, maximum=1.3, value=0.85, step=0.05)
            with gr.Row():
                num_steps = gr.Slider(label="ステップ数", minimum=10, maximum=80, value=40, step=1)
                seed_str = gr.Textbox(label="seed（空=ランダム）", value="")
            with gr.Row():
                btn_one = gr.Button("この設定で生成", variant="secondary")
                btn_gacha = gr.Button(f"🎲 声ガチャ ×{GACHA_N}", variant="primary")
        with gr.Column():
            out_audio = gr.Audio(label="単発生成", type="numpy", autoplay=True)
            out_info = gr.Markdown()
            btn_save = gr.Button("💾 この音声を保存")
            save_info = gr.Markdown()
            gacha_audios = [gr.Audio(label=f"ガチャ {i+1}", type="numpy") for i in range(GACHA_N)]
            gacha_info = gr.Markdown()
            btn_save_gacha = gr.Button("💾 ガチャ4本まとめて保存")
            save_gacha_info = gr.Markdown()
    gr.Markdown(f"保存先: `{SAVE_DIR}`")

    voice_preset.change(lambda k: VOICES[k], inputs=voice_preset, outputs=voice)
    style_preset.change(lambda k: STYLES[k], inputs=style_preset, outputs=style)
    btn_one.click(synth_one,
                  inputs=[text, voice, style, use_lora, duration_scale, num_steps, seed_str],
                  outputs=[out_audio, out_info])
    btn_gacha.click(synth_gacha,
                    inputs=[text, voice, style, use_lora, duration_scale, num_steps],
                    outputs=[*gacha_audios, gacha_info])
    btn_save.click(save_audio, inputs=[out_audio, text], outputs=save_info)
    btn_save_gacha.click(save_gacha, inputs=[text, *gacha_audios], outputs=save_gacha_info)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
