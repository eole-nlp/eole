const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const context = { window: {} };
vm.runInNewContext(
  fs.readFileSync("eole/server/web/workspace.js", "utf8"),
  context,
);
const { subtitleText } = context.window.EoleUI;
const text = `"R&D" < 'five' > &amp; --> next`;
assert.equal(subtitleText(text, "srt"), text);
assert.equal(
  subtitleText(text, "vtt"),
  `"R&amp;D" &lt; 'five' > &amp;amp; --&gt; next`,
);
