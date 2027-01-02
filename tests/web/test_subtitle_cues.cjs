const assert = require("node:assert/strict");
global.window = {};
require("../../eole/server/web/subtitle_cues.js");
const { lines, segment, warnings } = window.EoleCues;
const limits = { width: 10, maximum: 7, minimum: 1, speed: 20 };
assert.deepEqual(lines("Hello world", 5), ["Hello", "world"]);
assert.equal(lines("東京はとても美しい", 4).join(""), "東京はとても美しい");
const cue = { start: 0, end: 6, text: "Hello. Welcome to Paris today." };
const result = segment([cue], [{ text: "Hello.", start: 0, end: 1.75 }], {
  ...limits,
  width: 7,
});
assert.equal(result[0].end, 1.75);
assert.equal(result.at(-1).end, 6);
assert.equal(
  result
    .map((c) => c.text)
    .join(" ")
    .replace(/\s+/g, " "),
  cue.text,
);
assert.ok(result.every((c) => c.end - c.start >= 1));
assert.deepEqual(
  warnings({ start: 0, end: 0.25, text: "Hello world" }, limits),
  ["Short", "Line length", "Fast"],
);
