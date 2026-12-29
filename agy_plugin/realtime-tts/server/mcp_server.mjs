import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  ListResourcesRequestSchema,
  ListToolsRequestSchema,
  ReadResourceRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";
import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PLUGIN_ROOT = path.resolve(__dirname, "..");

const APP_URI = "ui://realtime-tts/app.html";
const APP_MIME = "text/html;profile=mcp-app";

const GATEWAY_URL = (process.env.TTS_GATEWAY_URL || "http://127.0.0.1:9885").replace(/\/+$/, "");
const UPSTREAM_URL = (process.env.TTS_UPSTREAM_URL || "http://127.0.0.1:9880").replace(/\/+$/, "");
const GPT_SOVITS_ROOT =
  process.env.GPT_SOVITS_ROOT ||
  path.join(os.homedir(), ".gemini", "antigravity", "scratch", "gpt_sovits_local");
const GPT_SOVITS_PYTHON =
  process.env.GPT_SOVITS_PYTHON ||
  path.join(os.homedir(), "miniconda3", "envs", "gpt_sovits", "python.exe");

function parseDataDir() {
  const idx = process.argv.indexOf("--data-dir");
  if (idx >= 0 && process.argv[idx + 1]) {
    return process.argv[idx + 1];
  }
  return path.join(os.homedir(), ".gemini", "config", "plugin-data", "realtime-tts");
}

const DATA_DIR = parseDataDir();
const LOG_DIR = path.join(DATA_DIR, "logs");
const PIDS_FILE = path.join(DATA_DIR, "pids.json");

function ensureDirs() {
  fs.mkdirSync(LOG_DIR, { recursive: true });
}

function gatewayOrigins() {
  const u = new URL(GATEWAY_URL);
  const httpOrigin = `${u.protocol}//${u.host}`;
  const wsProto = u.protocol === "https:" ? "wss:" : "ws:";
  const wsOrigin = `${wsProto}//${u.host}`;
  return { httpOrigin, wsOrigin };
}

function httpRequestJson(urlStr, options = {}) {
  const { method = "GET", body = null, timeoutMs = 2000 } = options;
  return new Promise((resolve, reject) => {
    const u = new URL(urlStr);
    const payload = body !== null ? Buffer.from(JSON.stringify(body), "utf8") : null;
    const req = http.request(
      {
        hostname: u.hostname,
        port: u.port || (u.protocol === "https:" ? 443 : 80),
        path: u.pathname + u.search,
        method,
        timeout: timeoutMs,
        headers: payload
          ? {
              "Content-Type": "application/json; charset=utf-8",
              "Content-Length": payload.length,
            }
          : {},
      },
      (res) => {
        const chunks = [];
        res.on("data", (c) => chunks.push(c));
        res.on("end", () => {
          const text = Buffer.concat(chunks).toString("utf8");
          let json = null;
          try {
            json = JSON.parse(text);
          } catch {
            // keep text
          }
          resolve({ status: res.statusCode || 0, json, text });
        });
      }
    );
    req.on("timeout", () => {
      req.destroy(new Error("timeout"));
    });
    req.on("error", reject);
    if (payload) req.write(payload);
    req.end();
  });
}

async function checkServiceStatus() {
  let gatewayOnline = false;
  let upstreamOnline = false;
  let queueSize = 0;
  let preprocessor = null;

  try {
    const res = await httpRequestJson(`${GATEWAY_URL}/api/health`, { timeoutMs: 1200 });
    if (res.status === 200 && res.json) {
      gatewayOnline = true;
      upstreamOnline = Boolean(res.json.upstream_ok);
      queueSize = Number(res.json.queue_size || 0);
      preprocessor = res.json.preprocessor || null;
    }
  } catch {
    // gateway offline, probe upstream directly
    try {
      const up = await httpRequestJson(`${UPSTREAM_URL}/openapi.json`, { timeoutMs: 1200 });
      upstreamOnline = up.status === 200;
    } catch {
      upstreamOnline = false;
    }
  }

  return {
    gatewayUrl: GATEWAY_URL,
    upstreamUrl: UPSTREAM_URL,
    gatewayOnline,
    upstreamOnline,
    queueSize,
    preprocessor,
    gptSovitsRoot: GPT_SOVITS_ROOT,
    pythonBin: GPT_SOVITS_PYTHON,
    logDir: LOG_DIR,
  };
}

function readPids() {
  try {
    if (fs.existsSync(PIDS_FILE)) {
      return JSON.parse(fs.readFileSync(PIDS_FILE, "utf8"));
    }
  } catch {
    // ignore
  }
  return {};
}

function writePids(pids) {
  ensureDirs();
  fs.writeFileSync(PIDS_FILE, JSON.stringify(pids, null, 2), "utf8");
}

function spawnDetachedPython(scriptName, args, logName) {
  ensureDirs();
  const py = fs.existsSync(GPT_SOVITS_PYTHON) ? GPT_SOVITS_PYTHON : "python";
  const logPath = path.join(LOG_DIR, logName);
  const outFd = fs.openSync(logPath, "a");
  const child = spawn(py, [scriptName, ...args], {
    cwd: GPT_SOVITS_ROOT,
    detached: true,
    windowsHide: true,
    stdio: ["ignore", outFd, outFd],
    env: {
      ...process.env,
      PYTHONUTF8: "1",
      PYTHONIOENCODING: "utf-8",
    },
  });
  child.unref();
  try {
    fs.closeSync(outFd);
  } catch {
    // ignore
  }
  return { pid: child.pid, logPath };
}

function killPidSafely(pid) {
  if (!pid || typeof pid !== "number") return false;
  try {
    if (process.platform === "win32") {
      spawn("taskkill", ["/PID", String(pid), "/T", "/F"], {
        windowsHide: true,
        stdio: "ignore",
      });
    } else {
      process.kill(pid, "SIGTERM");
    }
    return true;
  } catch {
    return false;
  }
}

async function manageServices(action) {
  const before = await checkServiceStatus();
  const pids = readPids();
  const started = [];
  const stopped = [];

  if (action === "start_upstream" || action === "start_all") {
    if (!before.upstreamOnline) {
      const upUrl = new URL(UPSTREAM_URL);
      const res = spawnDetachedPython(
        "api_v2.py",
        ["-a", upUrl.hostname, "-p", upUrl.port || "9880", "-c", "GPT_SoVITS/configs/tts_infer.yaml"],
        "gpt_sovits_api.log"
      );
      pids.upstream = res.pid;
      started.push(`GPT-SoVITS API (${UPSTREAM_URL}, pid=${res.pid})`);
    }
  }

  if (action === "start_gateway" || action === "start_all") {
    if (!before.gatewayOnline) {
      const gwUrl = new URL(GATEWAY_URL);
      const res = spawnDetachedPython(
        "tts_gateway.py",
        ["--host", gwUrl.hostname, "--port", gwUrl.port || "9885"],
        "tts_gateway.log"
      );
      pids.gateway = res.pid;
      started.push(`TTS Gateway (${GATEWAY_URL}, pid=${res.pid})`);
    }
  }

  if (action === "stop_all") {
    if (pids.gateway && killPidSafely(pids.gateway)) {
      stopped.push(`gateway pid=${pids.gateway}`);
      delete pids.gateway;
    }
    if (pids.upstream && killPidSafely(pids.upstream)) {
      stopped.push(`upstream pid=${pids.upstream}`);
      delete pids.upstream;
    }
    // Also try graceful upstream control exit if still reachable
    try {
      await httpRequestJson(`${UPSTREAM_URL}/control?command=exit`, { timeoutMs: 800 });
    } catch {
      // ignore
    }
  }

  writePids(pids);

  if (started.length > 0) {
    // Wait briefly so gateway comes online before returning status
    await new Promise((r) => setTimeout(r, 1800));
  }

  const after = await checkServiceStatus();
  return {
    action,
    started,
    stopped,
    status: after,
    note:
      started.some((s) => s.includes("GPT-SoVITS"))
        ? "GPT-SoVITS 推理后端正在后台加载模型（约需 8~15 秒），网关就绪后界面会自动亮绿灯。"
        : "",
  };
}

function loadAppHtml() {
  const htmlPath = process.env.REALTIME_TTS_APP_HTML || path.join(PLUGIN_ROOT, "ui", "dist", "app.html");
  if (!fs.existsSync(htmlPath)) {
    throw new Error(`UI bundle not found at ${htmlPath}. Run "npm run build:ui" first.`);
  }
  return fs.readFileSync(htmlPath, "utf8");
}

const server = new Server(
  {
    name: "realtime-tts",
    version: "1.0.0",
  },
  {
    capabilities: {
      tools: {},
      resources: {},
    },
  }
);

server.setRequestHandler(ListResourcesRequestSchema, async () => {
  const { httpOrigin, wsOrigin } = gatewayOrigins();
  return {
    resources: [
      {
        uri: APP_URI,
        name: "星辰实时 TTS 播放器",
        description: "GPT-SoVITS realtime streaming TTS player UI inside Antigravity",
        mimeType: APP_MIME,
        _meta: {
          ui: {
            prefersBorder: false,
            csp: {
              connectDomains: [httpOrigin, wsOrigin],
              resourceDomains: [httpOrigin],
            },
          },
        },
      },
    ],
  };
});

server.setRequestHandler(ReadResourceRequestSchema, async (request) => {
  if (request.params.uri !== APP_URI) {
    throw new Error(`Unknown resource URI: ${request.params.uri}`);
  }
  const { httpOrigin, wsOrigin } = gatewayOrigins();
  return {
    contents: [
      {
        uri: APP_URI,
        mimeType: APP_MIME,
        text: loadAppHtml(),
        _meta: {
          ui: {
            prefersBorder: false,
            csp: {
              connectDomains: [httpOrigin, wsOrigin],
              resourceDomains: [httpOrigin],
            },
          },
        },
      },
    ],
  };
});

server.setRequestHandler(ListToolsRequestSchema, async () => {
  return {
    tools: [
      {
        name: "open_realtime_tts",
        title: "实时 TTS 播放器",
        description:
          "Open the local GPT-SoVITS realtime streaming TTS player panel inside Antigravity. Optionally auto-start local TTS backend services.",
        inputSchema: {
          type: "object",
          properties: {
            autoStart: {
              type: "boolean",
              description: "If true, automatically start local 9880/9885 TTS services if they are offline.",
            },
          },
        },
        _meta: {
          ui: { resourceUri: APP_URI },
          "com.google.antigravity/ui": {
            entrypoints: [
              { type: "aux_pane", title: "实时 TTS 播放器", hideFloatingComposer: true },
              { type: "global", title: "实时 TTS 播放器" },
            ],
          },
        },
      },
      {
        name: "speak_text",
        title: "朗读文本",
        description:
          "Send text (Markdown supported) to the local realtime TTS queue so it is spoken aloud by GPT-SoVITS.",
        inputSchema: {
          type: "object",
          properties: {
            text: {
              type: "string",
              description: "Text to preprocess and enqueue for realtime TTS playback.",
            },
            title: {
              type: "string",
              description: "Optional short label shown in the queue.",
            },
          },
          required: ["text"],
        },
      },
      {
        name: "app_manage_services",
        title: "Manage local TTS services",
        description: "App-only tool to inspect, start, or stop local GPT-SoVITS (9880) and gateway (9885) processes.",
        inputSchema: {
          type: "object",
          properties: {
            action: {
              type: "string",
              enum: ["status", "start_all", "start_gateway", "start_upstream", "stop_all"],
              description: "Lifecycle action for local TTS services.",
            },
          },
          required: ["action"],
        },
        _meta: {
          ui: {
            visibility: ["app"],
          },
        },
      },
    ],
  };
});

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const name = request.params.name;
  const args = request.params.arguments || {};

  if (name === "open_realtime_tts") {
    let launchInfo = null;
    if (args.autoStart) {
      launchInfo = await manageServices("start_all");
    }
    const status = launchInfo ? launchInfo.status : await checkServiceStatus();
    const summary = [
      `实时 TTS 播放器已打开 (${status.gatewayUrl})`,
      `- 网关 (9885): ${status.gatewayOnline ? "在线" : "未启动（可在面板里一键启动）"}`,
      `- GPT-SoVITS (9880): ${status.upstreamOnline ? "在线" : "未启动（可在面板里一键启动）"}`,
      `- 当前队列数: ${status.queueSize}`,
    ].join("\n");
    return {
      content: [{ type: "text", text: summary }],
      structuredContent: {
        ...status,
        launchInfo,
      },
    };
  }

  if (name === "speak_text") {
    const text = String(args.text || "").trim();
    if (!text) {
      return {
        isError: true,
        content: [{ type: "text", text: "text 不能为空" }],
      };
    }
    try {
      const res = await httpRequestJson(`${GATEWAY_URL}/api/speak`, {
        method: "POST",
        body: {
          text,
          source: "mcp",
          title: String(args.title || "AGY 主动朗读"),
        },
        timeoutMs: 3000,
      });
      if (res.status === 200 && res.json?.accepted) {
        return {
          content: [
            {
              type: "text",
              text: `已加入实时 TTS 播放队列 (#${res.json.item.id})：${res.json.item.spoken_text.slice(0, 80)}`,
            },
          ],
          structuredContent: res.json,
        };
      }
      return {
        isError: true,
        content: [{ type: "text", text: `入队失败 (${res.status}): ${res.text}` }],
      };
    } catch (err) {
      return {
        isError: true,
        content: [
          {
            type: "text",
            text: `无法连接到本地 TTS 网关 (${GATEWAY_URL})：${err.message}。请先打开实时 TTS 播放器并点击一键启动服务。`,
          },
        ],
      };
    }
  }

  if (name === "app_manage_services") {
    const action = String(args.action || "status");
    const result = await manageServices(action);
    return {
      content: [{ type: "text", text: JSON.stringify(result) }],
      structuredContent: result,
    };
  }

  return {
    isError: true,
    content: [{ type: "text", text: `Unknown tool: ${name}` }],
  };
});

async function main() {
  const transport = new StdioServerTransport();
  await server.connect(transport);
}

main().catch((err) => {
  console.error("[realtime-tts mcp_server] fatal:", err);
  process.exit(1);
});
