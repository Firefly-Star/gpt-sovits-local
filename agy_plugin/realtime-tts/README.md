# 星辰实时 TTS 播放器 (Antigravity Plugin)

在 Antigravity 内部直接打开本地 **GPT-SoVITS 实时流式语音播放器**，并统一管理 AGY `Stop` Hook 自动播报。

## 功能特性

- **双原生入口**：
  - 右侧边栏 `+` 菜单直接打开「实时 TTS 播放器」（边聊天边听）
  - 左侧导航栏全页入口随时切换
- **自动播报 Hook**：打包了 `Stop` 生命周期 Hook，开启插件即自动把每次完整回复推送到朗读队列，关闭插件即整体静音。
- **一键拉起本地服务**：面板内直接一键启动本地 GPT-SoVITS 推理后端 (`9880`) 与网关 (`9885`)。
- **成熟文本预处理**：通过 `markdown-it-py` + `emoji` + `wetext` + 词表清洗 Markdown/代码块/数字/日期/英文缩写，代码块随机轮换不重复提示。
- **顺手快捷键**：
  - `N` 或 `Alt+N`：立即打断当前朗读并跳到最新一条
  - `Space`：暂停 / 继续
  - `Esc` / `S`：停止
  - `]`：下一条；`R`：重播

## 源码仓库

https://github.com/Firefly-Star/gpt-sovits-local
