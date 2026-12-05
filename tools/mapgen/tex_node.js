// stdin: [[tex, displayMode], ...]  stdout: [{html} | {error}, ...]
const katex = require("./katex/katex.min.js");
let s = "";
process.stdin.on("data", d => s += d).on("end", () => {
  const out = JSON.parse(s).map(([tex, display]) => {
    try { return { html: katex.renderToString(tex, { displayMode: display, throwOnError: true, strict: "error", output: "html" }) }; }
    catch (e) { return { error: String(e.message).split("\n")[0] }; }
  });
  process.stdout.write(JSON.stringify(out));
});
