@echo off
chcp 65001 >nul
cd /d "%~dp0"

if defined PYTHON_BIN (
    set "PY=%PYTHON_BIN%"
) else if exist "%USERPROFILE%\miniconda3\envs\gpt_sovits\python.exe" (
    set "PY=%USERPROFILE%\miniconda3\envs\gpt_sovits\python.exe"
) else if exist "%USERPROFILE%\anaconda3\envs\gpt_sovits\python.exe" (
    set "PY=%USERPROFILE%\anaconda3\envs\gpt_sovits\python.exe"
) else (
    set "PY=python"
)

echo 使用 Python: %PY%
echo [1/2] 启动 GPT-SoVITS 推理后端 (http://127.0.0.1:9880) ...
start "GPT-SoVITS API (9880)" cmd /k ""%PY%" api_v2.py -a 127.0.0.1 -p 9880 -c GPT_SoVITS/configs/tts_infer.yaml"

echo 等待推理后端初始化 (8秒)...
timeout /t 8 /nobreak >nul

echo [2/2] 启动实时 TTS 网关与网页前端 (http://127.0.0.1:9885) ...
start "Realtime TTS Web Gateway (9885)" cmd /k ""%PY%" tts_gateway.py --host 127.0.0.1 --port 9885"

timeout /t 3 /nobreak >nul
start "" "http://127.0.0.1:9885"

echo 全部启动完成！网页播放器已打开：http://127.0.0.1:9885
echo 快捷键：按 N / Alt+N 立刻跳到最新一条朗读，Space 暂停/继续，Esc 停止喵~
pause
