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

require("node:test")(
  "same-language reviews stay bound to the selected job",
  async () => {
    const history = control("sub-history"),
      open = control("sub-open"),
      save = control("sub-commit");
    const writes = [];
    let editor, delay;
    context.document.createDocumentFragment = element;
    context.document.createElement = (tag) => {
      const node = element();
      if (tag === "textarea") editor = node;
      return node;
    };
    context.EoleCues = { warnings: () => [] };
    control("sub-results").scrollIntoView = () => {};
    control("sub-player").pause = () => {};
    control("sub-player").currentTime = 2;
    context.fetch = async (url, options) => {
      if (options?.method === "PUT") writes.push(url);
      if (url.includes("/track") && delay) await delay;
      return {
        ok: true,
        json: async () => ({
          segments: [{ start: 0, end: 1, text: "Hi" }],
          translations: ["Bonjour"],
          done: ["French"],
          errors: {},
          status: "complete",
        }),
      };
    };
    async function select(id) {
      history.value = id;
      await history.onchange();
      control("sub-track").value = "French";
    }
    await select("first");
    await open.onclick();
    editor.value = "Salut";
    editor.oninput();
    context.confirm = () => false;
    await select("second");
    assert.equal(history.value, "first");
    assert.equal(editor.value, "Salut");
    context.confirm = () => true;
    await select("second");
    assert.equal(save.hidden, true);
    await save.onclick();
    assert.deepEqual(writes, []);
    await open.onclick();
    await save.onclick();
    assert.deepEqual(writes, [
      "/ui/subtitles/jobs/second/track?language=French",
    ]);
    let release;
    delay = new Promise((resolve) => {
      release = resolve;
    });
    const pending = open.onclick();
    await select("first");
    release();
    await pending;
    assert.equal(control("sub-results").hidden, true);
  },
);
