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
echo [1/2] 启动 GPT-SoVITS HTTP 流式接口 (http://127.0.0.1:9880) ...
start "GPT-SoVITS API" cmd /k ""%PY%" api_v2.py -a 127.0.0.1 -p 9880 -c GPT_SoVITS/configs/tts_infer.yaml"

echo 等待 API 初始化 (8秒)...
timeout /t 8 /nobreak >nul

echo [2/2] 启动简易 WebUI (http://127.0.0.1:7860) ...
start "GPT-SoVITS Simple WebUI" cmd /k ""%PY%" simple_webui.py"

echo 全部启动完成！请访问 http://127.0.0.1:7860 进行试听喵~
pause
