# GPT-SoVITS Local Streaming TTS (Backend + Simple WebUI)

基于 [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 整理的本地实时语音合成前后端方案：

- **后端 HTTP 流式 API（端口 `9880`）**：`api_v2.py`
  - 修复了 `_tts_pipeline_lock` 在模块导入阶段创建 `asyncio.Lock()` 导致的事件循环绑定问题，改为通过 `_get_tts_lock()` 延迟初始化。
  - 默认读取 `GPT_SoVITS/configs/tts_infer.yaml` 中的 `custom` 配置。
- **前端简易 WebUI（端口 `7860`）**：`simple_webui.py`
  - 基于 Gradio，默认请求 `http://127.0.0.1:9880`（可通过环境变量 `TTS_API_URL` 覆盖）。
  - 自动扫描 `GPT_weights_v2/*.ckpt` 与 `SoVITS_weights_v2/*.pth` 支持在线热切换权重。
  - 支持流式合成（`streaming_mode` 0–3）、`min_chunk_length` 调节、切句方式、语速/采样参数调节，并统计首包延迟（TTFB）与总耗时。
- **一键启动脚本（Windows）**：`start_tts.bat`
  - 自动查找 `PYTHON_BIN` 环境变量或 `%USERPROFILE%\miniconda3\envs\gpt_sovits\python.exe`（回退到 `python`），依次拉起 `9880` 后端与 `7860` 前端。

## 快速开始

1. 准备模型权重与预训练底模（仓库已通过 `.gitignore` 忽略权重文件）：
   - 底模放入 `GPT_SoVITS/pretrained_models/`
   - 自定义 GPT 权重放入 `GPT_weights_v2/`
   - 自定义 SoVITS 权重放入 `SoVITS_weights_v2/`
   - 若权重文件名与 `GPT_SoVITS/configs/tts_infer.yaml` 中 `custom` 段不同，请同步修改该配置。
2. 准备默认参考音频（可选）：
   - 在 `ref_audio/` 下放入 `ref_sample.wav` 与 `ref_text.txt`（详见 `ref_audio/README.md`）。
3. 启动服务：
   - Windows 可直接运行 `start_tts.bat`；
   - 或分别启动：
     ```bash
     python api_v2.py -a 127.0.0.1 -p 9880 -c GPT_SoVITS/configs/tts_infer.yaml
     python simple_webui.py
     ```
4. 浏览器访问 `http://127.0.0.1:7860`。
