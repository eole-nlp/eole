const assert = require("node:assert/strict");
const fs = require("node:fs");
const test = require("node:test");
const vm = require("node:vm");
const source = fs.readFileSync("eole/server/web/dictation.js", "utf8");
const ids = ["prompt", "tr-input"];
const targets = ids.map((id) => ({
  id,
  value: "",
  maxLength: -1,
  inputs: 0,
  focus() {},
  dispatchEvent(event) {
    assert.equal(event.type, "input");
    this.inputs++;
  },
}));
const buttons = ids.map((dictate) => ({
  dataset: { dictate },
  hidden: true,
  classList: { add() {}, remove() {} },
  getAttribute: () => "Dictate",
  setAttribute() {},
  append(wave) {
    this.wave = wave;
    wave.isConnected = true;
  },
}));
const events = {},
  notices = [],
  uploads = [];
let starts = 0,
  stops = 0,
  timer,
  reply;
class MediaRecorder {
  start() {
    this.state = "recording";
  }
  stop() {
    this.state = "inactive";
    this.ondataavailable({ data: new Blob(["voice"], { type: "audio/webm" }) });
    this.onstop();
  }
}
const mediaDevices = {
  async getUserMedia() {
    starts++;
    return { getTracks: () => [{ stop: () => stops++ }] };
  },
};
let sample = 0,
  closed = 0,
  measure;
class AudioContext {
  state = "running";
  createAnalyser() {
    return {
      fftSize: 32,
      getFloatTimeDomainData: (data) => data.fill(sample),
    };
  }
  createMediaStreamSource() {
    return { connect() {} };
  }
  async close() {
    closed++;
  }
}
const context = {
  document: {
    createElement: (tag) =>
      tag === "i"
        ? { style: {} }
        : {
            children: [],
            setAttribute() {},
            appendChild(bar) {
              this.children.push(bar);
              return bar;
            },
            remove() {
              this.isConnected = false;
            },
          },
    querySelectorAll: () => buttons,
    getElementById: (id) => targets[ids.indexOf(id)],
  },
  window: {
    addEventListener: (name, cb) => (events[name] = cb),
    AudioContext,
    matchMedia: () => ({ matches: false }),
  },
  EoleUI: {},
  navigator: { mediaDevices },
  MediaRecorder,
  Blob,
  Event,
  AbortController,
  toast: (message) => notices.push(message),
  setTimeout: (fn) => (timer = fn),
  clearTimeout: () => (timer = null),
  setInterval: (fn) => (measure = fn),
  clearInterval: () => (measure = null),
  async fetch(url, { method, body, signal }) {
    assert.equal(url, "/ui/transcribe");
    assert.equal(method, "POST");
    assert.equal(body.type, "audio/webm");
    assert.equal(stops, starts);
    uploads.push(signal);
    return { ok: true, json: async () => reply || { text: "Hello" } };
  },
};
const tick = () => new Promise((resolve) => setImmediate(resolve));

test("Chat and Translate share one cancellable microphone session", async () => {
  vm.runInNewContext(source, context);
  assert.equal(events["eole:state"], undefined);
  context.window.MediaRecorder = MediaRecorder;
  vm.runInNewContext(source, context);
  const detail = { models: [{ id: "speech", audio: true }] };
  events["eole:state"]({ detail });
  assert.ok(buttons.every((b) => b.hidden));
  detail.workspace = { models: { audio: "speech" } };
  events["eole:state"]({ detail });
  assert.ok(buttons.every((b) => !b.hidden));

  const [chat, translate] = buttons,
    [prompt, input] = targets;
  const recording = chat.onclick();
  await chat.onclick();
  assert.equal(starts, 1);
  assert.equal(chat.title, "Stop dictation");
  measure();
  const bars = chat.wave.children;
  assert.ok(bars.every((bar) => bar.style.height === "2px"));
  sample = 0.05;
  measure();
  const peak = bars.at(-1).style.height;
  assert.ok(parseInt(peak) > 2);
  sample = 0;
  measure();
  assert.equal(bars.at(-2).style.height, peak);
  assert.equal(bars.at(-1).style.height, "2px");
  prompt.value = "My draft";
  await chat.onclick();
  await recording;
  assert.equal(prompt.value, "My draft Hello");
  assert.equal(prompt.inputs, 1);
  assert.equal(prompt.ariaBusy, "false");
  assert.equal(timer, null);
  assert.equal(measure, null);
  assert.equal(chat.wave.isConnected, false);
  assert.equal(closed, 1);

  context.window.matchMedia = () => ({ matches: true });
  const automatic = translate.onclick();
  await tick();
  measure();
  assert.equal(translate.wave.children.length, 1);
  timer();
  await automatic;
  assert.equal(translate.wave.isConnected, false);
  assert.equal(closed, 2);
  assert.equal(input.value, "Hello");
  assert.equal(input.inputs, 1);

  const discarded = chat.onclick();
  await tick();
  events["eole:view"]();
  await discarded;
  assert.equal(measure, null);
  assert.equal(closed, 3);
  assert.equal(stops, 3);
  assert.equal(uploads.length, 2);

  delete context.window.AudioContext;
  let finish;
  reply = new Promise((resolve) => (finish = resolve));
  const pending = translate.onclick();
  await tick();
  await translate.onclick();
  await tick();
  assert.equal(translate.title, "Transcribing…");
  context.EoleUI.cancelDictation("tr-input");
  assert.ok(uploads.at(-1).aborted);
  const replacement = translate.onclick();
  finish({ text: "Stale" });
  await pending;
  assert.equal(input.value, "Hello");
  assert.equal(translate.title, "Stop dictation");
  events.keydown({ key: "Escape" });
  await replacement;
  assert.equal(stops, starts);
  assert.equal(uploads.length, 3);

  const waiting = chat.onclick();
  events.pagehide();
  await waiting;
  assert.equal(stops, starts);
  assert.equal(uploads.length, 3);
  mediaDevices.getUserMedia = async () => {
    throw new Error("Denied");
  };
  await chat.onclick();
  assert.deepEqual(notices, ["Denied"]);
  assert.equal(chat.disabled, false);
  assert.equal(prompt.value, "My draft Hello");
});

// Exercise dictation and the real file queue together, including the POST payload.
async function translationQueue() {
  const elements = new Map(),
    payloads = [];
  function element(id) {
    if (!elements.has(id))
      elements.set(id, {
        id,
        value: "",
        classList: { toggle() {}, add() {}, remove() {} },
        addEventListener() {},
        getAttribute: () => "Dictate",
        setAttribute() {},
        focus() {},
        dispatchEvent(event) {
          this[`on${event.type}`]?.();
        },
      });
    return elements.get(id);
  }
  const mic = element("mic");
  mic.dataset = { dictate: "tr-input" };
  const page = vm.createContext({
    document: {
      getElementById: element,
      querySelectorAll: (selector) =>
        selector === "[data-dictate]" ? [mic] : [],
      addEventListener() {},
    },
    window: { MediaRecorder, addEventListener() {} },
    navigator: {
      mediaDevices: { getUserMedia: async () => ({ getTracks: () => [] }) },
    },
    EoleUI: {
      escape: String,
      async *events() {
        yield { type: "done", text: "Translated", complete: true, stats: {} };
      },
    },
    async fetch(url, options) {
      if (url === "/ui/transcribe")
        return { ok: true, json: async () => ({ text: "Dictated" }) };
      assert.equal(url, "/ui/translate");
      payloads.push(JSON.parse(options.body).text);
    },
    MediaRecorder,
    Blob,
    Event,
    AbortController,
    TextDecoder,
    crypto: require("node:crypto"),
    setTimeout,
    clearTimeout,
    toast: assert.fail,
  });
  vm.runInContext(source, page);
  vm.runInContext(
    fs.readFileSync("eole/server/web/translator.js", "utf8"),
    page,
  );
  const files = ["First", "Second"].map((text) => ({
    name: `${text}.txt`,
    arrayBuffer: () => new Blob([text]).arrayBuffer(),
  }));
  await element("tr-file-input").onchange({ target: { files } });
  const click = (target) => element("tr-file-list").onclick({ target });
  const open = (i) => click({ closest: () => ({ dataset: { trFile: i } }) });
  const runAll = () => click({ id: "tr-run-all", closest: () => null });
  return { mic, input: element("tr-input"), payloads, open, runAll };
}

test("Translate all sends each file's typed and dictated draft", async () => {
  const { mic, input, payloads, open, runAll } = await translationQueue();
  input.value += " edited";
  input.oninput();
  await open(1);
  const recording = mic.onclick();
  await tick();
  await mic.onclick();
  await recording;
  assert.equal(input.value, "Second Dictated");
  await runAll();
  assert.deepEqual(payloads, ["First edited", "Second Dictated"]);
});

test("Translate all does not replace the draft or cancel active dictation", async () => {
  const { mic, input, payloads, open, runAll } = await translationQueue();
  await open(1);
  const recording = mic.onclick();
  await tick();
  await runAll();
  assert.deepEqual(payloads, []);
  assert.equal(mic.title, "Stop dictation");
  await mic.onclick();
  await recording;
  assert.equal(input.value, "Second Dictated");
});
