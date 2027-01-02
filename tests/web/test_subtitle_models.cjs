const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const handlers = [];
const controls = new Map();
function element() {
  return {
    value: "",
    children: [],
    append(child) {
      this.children.push(child);
    },
    replaceChildren(...children) {
      this.children = children;
    },
    querySelectorAll(selector) {
      const boxes = this.children.map((label) => label.children[0]);
      return selector === ":checked"
        ? boxes.filter((box) => box.checked)
        : boxes;
    },
  };
}
function control(id) {
  if (!controls.has(id)) controls.set(id, element());
  return controls.get(id);
}
const context = {
  window: {
    addEventListener(type, handler) {
      if (type === "eole:state") handlers.push(handler);
    },
  },
  document: { getElementById: control, createElement: element },
  localStorage: { getItem: () => null },
  Option: class {},
  clearTimeout,
};
function load(name) {
  vm.runInNewContext(
    fs.readFileSync("eole/server/web/" + name + ".js", "utf8"),
    context,
  );
}
load("workspace");
context.EoleUI = context.window.EoleUI;
load("subtitles");
function refresh(style) {
  const translation = {
    available: true,
    prompt_style: style,
    languages: ["French"],
    target: "French",
  };
  for (const handler of handlers)
    handler({ detail: { models: [{ id: "mt", translation }] } });
}
for (const style of ["raw", "instruction", "raw", "instruction"]) {
  refresh(style);
  const available = style === "instruction";
  assert.equal(control("sub-settings").disabled, !available);
  assert.equal(control("sub-unavailable").hidden, available);
  assert.equal(
    control("sub-targets").querySelectorAll(":checked").length,
    available ? 1 : 0,
  );
  assert.equal(control("sub-translate").disabled, true); // No transcript yet.
}
