import io
import os
import glob
import time
import wave
import httpx
import numpy as np
import gradio as gr
from text_normalizer import normalize_mixed_text, split_mixed_segments

API_URL = os.environ.get("TTS_API_URL", "http://127.0.0.1:9880")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REF_AUDIO = os.path.join(BASE_DIR, "ref_audio", "ref_sample.wav")
DEFAULT_REF_TEXT_FILE = os.path.join(BASE_DIR, "ref_audio", "ref_text.txt")

FT_GPT_DEFAULT = "GPT_weights_v2/my_voice-e5.ckpt"
FT_SOVITS_DEFAULT = "SoVITS_weights_v2/my_voice_e4_s92.pth"
BASE_GPT_DEFAULT = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
BASE_SOVITS_DEFAULT = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"

default_ref_text = ""
if os.path.exists(DEFAULT_REF_TEXT_FILE):
    with open(DEFAULT_REF_TEXT_FILE, "r", encoding="utf-8") as f:
        default_ref_text = f.read().strip()


def list_weights():
    gpt_globs = [
        os.path.join(BASE_DIR, "GPT_weights_v2", "*.ckpt"),
        os.path.join(BASE_DIR, "GPT_SoVITS", "pretrained_models", "gsv-v2final-pretrained", "*.ckpt"),
    ]
    sovits_globs = [
        os.path.join(BASE_DIR, "SoVITS_weights_v2", "*.pth"),
        os.path.join(BASE_DIR, "GPT_SoVITS", "pretrained_models", "gsv-v2final-pretrained", "*.pth"),
    ]
    gpt_list = sorted(
        {os.path.relpath(p, BASE_DIR).replace("\\", "/") for g in gpt_globs for p in glob.glob(g)}
    )
    sovits_list = sorted(
        {os.path.relpath(p, BASE_DIR).replace("\\", "/") for g in sovits_globs for p in glob.glob(g)}
    )
    return gpt_list, sovits_list


def switch_weights(gpt_path: str, sovits_path: str):
    msgs = []
    try:
        with httpx.Client(timeout=60.0) as client:
            if gpt_path:
                r1 = client.get(f"{API_URL}/set_gpt_weights", params={"weights_path": gpt_path})
                msgs.append(f"GPT -> {gpt_path}: {r1.status_code} {r1.text}")
            if sovits_path:
                r2 = client.get(f"{API_URL}/set_sovits_weights", params={"weights_path": sovits_path})
                msgs.append(f"SoVITS -> {sovits_path}: {r2.status_code} {r2.text}")
    except Exception as e:
        return f"切换失败: {e}"
    return " | ".join(msgs)


def _stitch_wav_bytes(wav_chunks: list[bytes], pause_ms: int = 80) -> bytes:
    """Concatenate multiple mono 16-bit PCM WAV byte buffers with a short pause."""
    if len(wav_chunks) == 1:
        return wav_chunks[0]
    arrays = []
    sample_rate = 32000
    n_channels = 1
    sampwidth = 2
    for idx, raw in enumerate(wav_chunks):
        with wave.open(io.BytesIO(raw), "rb") as w:
            sample_rate = w.getframerate()
            n_channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            frames = w.readframes(w.getnframes())
        arr = np.frombuffer(frames, dtype=np.int16)
        arrays.append(arr)
        if idx < len(wav_chunks) - 1 and pause_ms > 0:
            pause_samples = int(sample_rate * pause_ms / 1000.0) * n_channels
            arrays.append(np.zeros(pause_samples, dtype=np.int16))
    merged = np.concatenate(arrays)
    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as w_out:
        w_out.setnchannels(n_channels)
        w_out.setsampwidth(sampwidth)
        w_out.setframerate(sample_rate)
        w_out.writeframes(merged.tobytes())
    return out_buf.getvalue()


def _set_weights_sync(client: httpx.Client, gpt_path: str, sovits_path: str) -> None:
    r1 = client.get(f"{API_URL}/set_gpt_weights", params={"weights_path": gpt_path})
    r1.raise_for_status()
    r2 = client.get(f"{API_URL}/set_sovits_weights", params={"weights_path": sovits_path})
    r2.raise_for_status()


def _is_silent_wav(raw: bytes) -> bool:
    """Return True if a WAV byte buffer has zero or near-zero RMS energy."""
    with wave.open(io.BytesIO(raw), "rb") as w:
        arr = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if arr.size == 0:
        return True
    return float(np.max(np.abs(arr))) < 10.0


def apply_mixed_preset():
    return 15, 0.8, 1.0, "cut5", True


def synthesize_tts(
    text: str,
    text_lang: str,
    ref_audio_path: str,
    prompt_text: str,
    prompt_lang: str,
    streaming_mode: int,
    min_chunk_length: int,
    speed_factor: float,
    top_k: int,
    temperature: float,
    text_split_method: str,
    enable_norm: bool,
    synth_strategy: str,
    cur_gpt_weight: str,
    cur_sovits_weight: str,
):
    if not text or not text.strip():
        yield None, "请输入要合成的文本"
        return
    if not ref_audio_path or not os.path.exists(ref_audio_path):
        yield None, "请先选择或上传参考音频"
        return

    raw_text = text.strip()
    proc_text = normalize_mixed_text(raw_text) if enable_norm else raw_text
    norm_note = f" | 规范化: {proc_text}" if (enable_norm and proc_text != raw_text) else ""

    if synth_strategy in ("中英双模智能路由 (中文微调 + 英文底模，非流式)", "纯英文底模直出 (非流式)"):
        t0 = time.perf_counter()
        restore_gpt = cur_gpt_weight or FT_GPT_DEFAULT
        restore_sovits = cur_sovits_weight or FT_SOVITS_DEFAULT
        if synth_strategy == "纯英文底模直出 (非流式)":
            segments = [(proc_text, "en")]
        else:
            segments = split_mixed_segments(proc_text)

        yield None, f"正在执行双模路由合成（共 {len(segments)} 段）...{norm_note}"
        wav_parts = []
        active_mode = None
        try:
            with httpx.Client(timeout=180.0) as client:
                for seg_text, route in segments:
                    target_gpt = BASE_GPT_DEFAULT if route == "en" else restore_gpt
                    target_sovits = BASE_SOVITS_DEFAULT if route == "en" else restore_sovits
                    if active_mode != route:
                        _set_weights_sync(client, target_gpt, target_sovits)
                        active_mode = route
                    seg_payload = {
                        "text": seg_text,
                        "text_lang": "en" if route == "en" else text_lang,
                        "ref_audio_path": ref_audio_path,
                        "prompt_text": prompt_text.strip() if prompt_text else "",
                        "prompt_lang": prompt_lang,
                        "top_k": int(top_k),
                        "top_p": 1.0,
                        "temperature": float(temperature),
                        "text_split_method": text_split_method,
                        "batch_size": 1,
                        "speed_factor": float(speed_factor),
                        "media_type": "wav",
                        "streaming_mode": 0,
                    }
                    resp = client.post(f"{API_URL}/tts", json=seg_payload)
                    if resp.status_code != 200:
                        yield None, f"API 错误 ({resp.status_code}): {resp.text}"
                        return
                    wav_bytes = resp.content
                    if _is_silent_wav(wav_bytes):
                        seg_payload["speed_factor"] = 1.0
                        seg_payload["temperature"] = 0.75
                        retry_resp = client.post(f"{API_URL}/tts", json=seg_payload)
                        if retry_resp.status_code == 200 and not _is_silent_wav(retry_resp.content):
                            wav_bytes = retry_resp.content
                    wav_parts.append(wav_bytes)
                if active_mode != "zh":
                    _set_weights_sync(client, restore_gpt, restore_sovits)
        except Exception as e:
            yield None, f"双模路由失败: {e}"
            return

        merged_wav = _stitch_wav_bytes(wav_parts, pause_ms=80)
        total_time = time.perf_counter() - t0
        route_summary = " -> ".join(f"{r}({len(s)}字)" for s, r in segments)
        yield merged_wav, f"双模路由完成！分段: [{route_summary}] | 总耗时: {total_time:.2f}s | 大小: {len(merged_wav) / 1024:.1f} KB{norm_note}"
        return

    payload = {
        "text": proc_text,
        "text_lang": text_lang,
        "ref_audio_path": ref_audio_path,
        "prompt_text": prompt_text.strip() if prompt_text else "",
        "prompt_lang": prompt_lang,
        "top_k": int(top_k),
        "top_p": 1.0,
        "temperature": float(temperature),
        "text_split_method": text_split_method,
        "batch_size": 1,
        "speed_factor": float(speed_factor),
        "media_type": "wav",
        "streaming_mode": int(streaming_mode),
        "min_chunk_length": int(min_chunk_length),
        "overlap_length": 2,
        "parallel_infer": True,
    }

    t0 = time.perf_counter()
    first_chunk_time = None
    total_bytes = 0
    pending = bytearray()
    header_sent = False

    try:
        with httpx.Client(timeout=180.0) as client:
            with client.stream("POST", f"{API_URL}/tts", json=payload) as resp:
                if resp.status_code != 200:
                    err = resp.read().decode("utf-8", errors="ignore")
                    yield None, f"API 错误 ({resp.status_code}): {err}"
                    return

                for chunk in resp.iter_bytes():
                    if not chunk:
                        continue
                    total_bytes += len(chunk)
                    pending.extend(chunk)

                    if not header_sent:
                        # 确保 44 字节 WAV 头与首批 PCM 数据一起发出，且 PCM 部分 2 字节对齐
                        if len(pending) <= 44:
                            continue
                        pcm_even = ((len(pending) - 44) // 2) * 2
                        if pcm_even <= 0:
                            continue
                        send_len = 44 + pcm_even
                        first_chunk_time = time.perf_counter() - t0
                        header_sent = True
                        yield (
                            bytes(pending[:send_len]),
                            f"流式播放中... 首包延迟: {first_chunk_time:.2f}s | 已接收: {total_bytes / 1024:.1f} KB",
                        )
                        del pending[:send_len]
                    else:
                        even_len = (len(pending) // 2) * 2
                        if even_len > 0:
                            yield (
                                bytes(pending[:even_len]),
                                f"流式播放中... 首包延迟: {first_chunk_time:.2f}s | 已接收: {total_bytes / 1024:.1f} KB",
                            )
                            del pending[:even_len]

                if pending:
                    if first_chunk_time is None:
                        first_chunk_time = time.perf_counter() - t0
                    yield (
                        bytes(pending),
                        f"流式播放中... 首包延迟: {first_chunk_time:.2f}s | 已接收: {total_bytes / 1024:.1f} KB",
                    )
                    pending.clear()
    except Exception as e:
        yield None, f"请求失败（请确认 api_v2.py 已启动）: {e}"
        return

    total_time = time.perf_counter() - t0
    ttfb_str = f"{first_chunk_time:.2f}s" if first_chunk_time is not None else "-"
    yield (
        gr.skip(),
        f"完成！首包延迟: {ttfb_str} | 总耗时: {total_time:.2f}s | 总大小: {total_bytes / 1024:.1f} KB | 模式: streaming_mode={streaming_mode}, min_chunk={min_chunk_length}{norm_note}",
    )


gpt_choices, sovits_choices = list_weights()
default_gpt = "GPT_weights_v2/my_voice-e5.ckpt" if "GPT_weights_v2/my_voice-e5.ckpt" in gpt_choices else (gpt_choices[0] if gpt_choices else None)
default_sovits = "SoVITS_weights_v2/my_voice_e4_s92.pth" if "SoVITS_weights_v2/my_voice_e4_s92.pth" in sovits_choices else (sovits_choices[0] if sovits_choices else None)

with gr.Blocks(title="我的专属实时 TTS (GPT-SoVITS v2)") as demo:
    gr.Markdown("## 我的专属实时 TTS（基于本地 HTTP 流式接口 `127.0.0.1:9880/tts`）")
    with gr.Row():
        gpt_dd = gr.Dropdown(gpt_choices, value=default_gpt, label="GPT 权重 (.ckpt)")
        sovits_dd = gr.Dropdown(sovits_choices, value=default_sovits, label="SoVITS 权重 (.pth)")
        switch_btn = gr.Button("切换权重")
    switch_status = gr.Textbox(label="权重状态", value="当前已切换至 e5.ckpt + e4_s92.pth（保留更多英文泛化能力）", interactive=False)

    with gr.Row():
        with gr.Column(scale=3):
            text_in = gr.Textbox(
                label="要合成的文本",
                lines=4,
                placeholder="输入想说的话...",
                value="主人你好呀！今天天气真不错，本地实时语音已经顺利跑起来啦喵！",
            )
            with gr.Row():
                text_lang = gr.Dropdown(["zh", "en", "ja", "auto"], value="zh", label="目标语种")
                text_split = gr.Dropdown(
                    ["cut5", "cut1", "cut2", "cut3", "cut4", "cut0"],
                    value="cut5",
                    label="切句方式 (cut5 按标点)",
                )
                streaming_mode = gr.Dropdown(
                    [("关闭流式 (0)", 0), ("流式-高质量 (1)", 1), ("流式-均衡 (2)", 2), ("流式-最快响应 (3)", 3)],
                    value=3,
                    label="流式模式",
                )
            with gr.Row():
                min_chunk = gr.Slider(6, 24, value=10, step=1, label="min_chunk_length (越小首包越快)")
                speed_factor = gr.Slider(0.6, 1.5, value=1.0, step=0.05, label="语速")
                top_k = gr.Slider(1, 50, value=10, step=1, label="top_k")
                temperature = gr.Slider(0.1, 1.2, value=0.75, step=0.05, label="temperature")
            with gr.Row():
                enable_norm = gr.Checkbox(value=True, label="开启中英混排规范化（缩写逐字母/单词读法修正）")
                synth_strategy = gr.Dropdown(
                    [
                        "常规流式 (当前选中权重)",
                        "中英双模智能路由 (中文微调 + 英文底模，非流式)",
                        "纯英文底模直出 (非流式)",
                    ],
                    value="常规流式 (当前选中权重)",
                    label="合成策略",
                )
                preset_btn = gr.Button("应用「中英混排」推荐参数")
            run_btn = gr.Button("合成语音", variant="primary")
        with gr.Column(scale=2):
            ref_audio = gr.Audio(
                label="参考音频（默认已加载 ref_sample.wav）",
                type="filepath",
                value=DEFAULT_REF_AUDIO if os.path.exists(DEFAULT_REF_AUDIO) else None,
            )
            prompt_text = gr.Textbox(label="参考音频文本", lines=2, value=default_ref_text)
            prompt_lang = gr.Dropdown(["zh", "en", "ja"], value="zh", label="参考音频语种")

    audio_out = gr.Audio(label="合成结果（边收边播）", streaming=True, autoplay=True, format="wav")
    status_out = gr.Textbox(label="状态 / 延迟统计", interactive=False)

    switch_btn.click(fn=switch_weights, inputs=[gpt_dd, sovits_dd], outputs=[switch_status])
    preset_btn.click(
        fn=apply_mixed_preset,
        inputs=[],
        outputs=[top_k, temperature, speed_factor, text_split, enable_norm],
    )
    run_btn.click(
        fn=synthesize_tts,
        inputs=[
            text_in, text_lang, ref_audio, prompt_text, prompt_lang,
            streaming_mode, min_chunk, speed_factor, top_k, temperature, text_split,
            enable_norm, synth_strategy, gpt_dd, sovits_dd,
        ],
        outputs=[audio_out, status_out],
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
