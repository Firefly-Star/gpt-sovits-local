import os
import glob
import time
import httpx
import gradio as gr

API_URL = os.environ.get("TTS_API_URL", "http://127.0.0.1:9880")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_REF_AUDIO = os.path.join(BASE_DIR, "ref_audio", "ref_sample.wav")
DEFAULT_REF_TEXT_FILE = os.path.join(BASE_DIR, "ref_audio", "ref_text.txt")

default_ref_text = ""
if os.path.exists(DEFAULT_REF_TEXT_FILE):
    with open(DEFAULT_REF_TEXT_FILE, "r", encoding="utf-8") as f:
        default_ref_text = f.read().strip()


def list_weights():
    gpt_list = sorted(
        [os.path.relpath(p, BASE_DIR).replace("\\", "/") for p in glob.glob(os.path.join(BASE_DIR, "GPT_weights_v2", "*.ckpt"))]
    )
    sovits_list = sorted(
        [os.path.relpath(p, BASE_DIR).replace("\\", "/") for p in glob.glob(os.path.join(BASE_DIR, "SoVITS_weights_v2", "*.pth"))]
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
):
    if not text or not text.strip():
        yield None, "请输入要合成的文本"
        return
    if not ref_audio_path or not os.path.exists(ref_audio_path):
        yield None, "请先选择或上传参考音频"
        return

    payload = {
        "text": text.strip(),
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
        f"完成！首包延迟: {ttfb_str} | 总耗时: {total_time:.2f}s | 总大小: {total_bytes / 1024:.1f} KB | 模式: streaming_mode={streaming_mode}, min_chunk={min_chunk_length}",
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
    run_btn.click(
        fn=synthesize_tts,
        inputs=[text_in, text_lang, ref_audio, prompt_text, prompt_lang, streaming_mode, min_chunk, speed_factor, top_k, temperature, text_split],
        outputs=[audio_out, status_out],
    )

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
