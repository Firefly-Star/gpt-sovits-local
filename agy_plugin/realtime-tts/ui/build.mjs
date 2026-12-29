import { build } from "esbuild";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const entryPath = path.join(__dirname, "src", "app.js");
const templatePath = path.join(__dirname, "src", "template.html");
const outDir = path.join(__dirname, "dist");
const outHtmlPath = path.join(outDir, "app.html");

const result = await build({
  entryPoints: [entryPath],
  bundle: true,
  minify: true,
  format: "iife",
  target: ["es2020"],
  write: false,
});

const jsCode = result.outputFiles[0].text;
const template = fs.readFileSync(templatePath, "utf8");
const safeScript = `<script>\n${jsCode.replace(/<\/script>/gi, "<\\/script>")}\n</script>`;
const finalHtml = template.replace("<!-- INLINE_BUNDLE_SCRIPT -->", safeScript);

fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(outHtmlPath, finalHtml, "utf8");
console.log(`Built ${outHtmlPath} (${(Buffer.byteLength(finalHtml, "utf8") / 1024).toFixed(1)} KB)`);
