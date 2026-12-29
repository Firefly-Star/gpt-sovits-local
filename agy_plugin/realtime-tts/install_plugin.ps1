param(
    [string]$PythonBin = "$env:USERPROFILE\miniconda3\envs\gpt_sovits\python.exe"
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$TargetDir = Join-Path $env:USERPROFILE ".gemini\config\plugins\realtime-tts"

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
Copy-Item -Path (Join-Path $PSScriptRoot "*") -Destination $TargetDir -Recurse -Force -Exclude "install_plugin.ps1"

$mcpCfg = Get-Content (Join-Path $TargetDir "mcp_config.json") -Raw
$mcpCfg = $mcpCfg.Replace("<PATH_TO_GPT_SOVITS_LOCAL>", $RepoRoot.Replace("\", "\\")).Replace("<PATH_TO_GPT_SOVITS_PYTHON>", $PythonBin.Replace("\", "\\"))
Set-Content (Join-Path $TargetDir "mcp_config.json") -Value $mcpCfg -Encoding UTF8

$hookCfg = @{
    "realtime-tts-speaker" = @{
        enabled = $true
        Stop = @(
            @{
                type = "command"
                command = "$PythonBin $(Join-Path $RepoRoot 'agy_tts_hook.py')"
                timeout = 5
            }
        )
    }
} | ConvertTo-Json -Depth 6
Set-Content (Join-Path $TargetDir "hooks.json") -Value $hookCfg -Encoding UTF8

Push-Location $TargetDir
npm install --no-audit --no-fund
npm run build:ui
Pop-Location

Write-Host "Installed Antigravity plugin to $TargetDir"
