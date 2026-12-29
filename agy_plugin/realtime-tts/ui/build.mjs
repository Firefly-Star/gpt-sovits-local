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
// Verify generated JS parses cleanly before inlining
new Function(jsCode);

const template = fs.readFileSync(templatePath, "utf8");
const placeholder = "<!-- INLINE_BUNDLE_SCRIPT -->";
const splitIdx = template.indexOf(placeholder);
if (splitIdx < 0) {
  throw new Error(`Placeholder ${placeholder} not found in ${templatePath}`);
}
const safeScript = `<script>\n${jsCode.replace(/<\/script>/gi, "<\\/script>")}\n</script>`;
// Use slice concatenation instead of String.prototype.replace to avoid $&, $`, $' expansion bugs!
const finalHtml = template.slice(0, splitIdx) + safeScript + template.slice(splitIdx + placeholder.length);

// Post-build sanity check on the emitted HTML script block
const scriptMatch = finalHtml.match(/<script>\n([\s\S]*?)\n<\/script>/);
if (!scriptMatch || scriptMatch[1].includes("<!DOCTYPE html>")) {
  throw new Error("Post-build HTML script integrity check failed");
}
new Function(scriptMatch[1]);

fs.mkdirSync(outDir, { recursive: true });
fs.writeFileSync(outHtmlPath, finalHtml, "utf8");
console.log(`Built & verified ${outHtmlPath} (${(Buffer.byteLength(finalHtml, "utf8") / 1024).toFixed(1)} KB)`);
