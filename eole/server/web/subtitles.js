"use strict";
(() => {
  const $ = (name) => document.getElementById("sub-" + name);
  let media, transcript, controller;
  let speechModels = [];
  function resetTimings() {
    const selected = speechModels.find((m) => m.id === $("model").value);
    $("words").checked = !!selected?.speech?.words;
  }
  $("model").onchange = () => {
    EoleUI.rememberModel("audio", $("model").value);
    resetTimings();
  };
  let models = [],
    timer;
  const endpoint = "/ui/subtitles/jobs";
  const selected = () =>
    Array.from($("targets").querySelectorAll(":checked"), (c) => c.value);
  function count() {
    $("count").textContent = selected().length + " targets";
    $("translate").disabled = !transcript || !selected().length;
  }
  function languages() {
    const translation = models.find((m) => m.id === $("mt").value)?.translation;
    $("settings").disabled = !translation;
    $("unavailable").hidden = !!translation;
    const options = translation?.languages || [];
    const codes = translation?.codes || {};
    const source =
      options.find((l) => codes[l] === $("lang").value.trim()) || "auto";
    $("source").replaceChildren(
      ...["auto", ...options].map((l) => new Option(l, l)),
    );
    $("source").value = source;
    $("targets").replaceChildren(
      ...options.map((name) => {
        const label = document.createElement("label"),
          box = document.createElement("input");
        box.type = "checkbox";
        box.value = name;
        box.checked = name === translation?.target;
        label.append(box, " " + name);
        return label;
      }),
    );
    $("source").onchange();
  }
  $("source").onchange = () => {
    for (const box of $("targets").querySelectorAll("input")) {
      box.disabled = box.value === $("source").value;
      if (box.disabled) box.checked = false;
    }
    count();
  };
  $("mt").onchange = languages;
  $("targets").onchange = count;
  $("lang").onchange = () => {
    const codes =
      models.find((m) => m.id === $("mt").value)?.translation.codes || {};
    $("source").value =
      Object.keys(codes).find((l) => codes[l] === $("lang").value.trim()) ||
      "auto";
    $("source").onchange();
  };
  let lastModels;
  window.addEventListener("eole:state", ({ detail }) => {
    const next = detail.models.filter(
      (m) =>
        m.translation?.available &&
        m.translation.prompt_style === "instruction",
    );
    const signature = JSON.stringify(next.map((m) => [m.id, m.translation]));
    if (signature === lastModels) return;
    lastModels = signature;
    models = next;
    const id = EoleUI.chooseModel(detail, "translate", models, $("mt").value);
    $("mt").replaceChildren(...models.map((m) => new Option(m.id, m.id)));
    $("mt").value = id;
    languages();
  });
  function choose(list) {
    for (const box of $("targets").querySelectorAll("input"))
      box.checked = !box.disabled && (!list || list.includes(box.value));
    count();
  }
  $("all").onclick = () => choose();
  $("none").onclick = () => choose([]);
  $("preset").onclick = () =>
    localStorage.setItem("eole.sub.targets", JSON.stringify(selected()));
  $("restore").onclick = () =>
    choose(JSON.parse(localStorage.getItem("eole.sub.targets") || "[]"));
  const key = () => $("history").value;
  const url = () => endpoint + "/" + key();
  function historyList() {
    const jobs = JSON.parse(localStorage.getItem("eole.sub.jobs") || "[]");
    $("history").replaceChildren(...jobs.map((j) => new Option(j.label, j.id)));
    $("jobs").hidden = !jobs.length;
    return jobs;
  }
  function report(e) {
    $("message").textContent = e.message;
  }
  async function refresh() {
    clearTimeout(timer);
    if (!key()) return;
    const id = key();
    try {
      const state = await (await checked(await fetch(url()))).json();
      if (key() !== id) return;
      const active = ["queued", "running"].includes(state.status);
      $("progress").max = state.total || 1;
      $("progress").value = state.count || 0;
      $("jobstate").textContent = [
        state.status,
        state.current,
        state.done.length + " languages complete",
        (state.count || 0) + " / " + (state.total || 0) + " cues",
        ...Object.entries(state.errors).map(([l, e]) => l + " — " + e),
      ]
        .filter(Boolean)
        .join(" · ");
      $("zip").disabled = !state.done.length;
      $("resume").hidden = active || state.status === "complete";
      $("pause").hidden = !active;
      $("delete").disabled = active;
      if (active) timer = setTimeout(refresh, 1200);
    } catch (e) {
      report(e);
    }
  }
  $("history").onchange = refresh;
  $("translate").onclick = async () => {
    $("translate").disabled = true;
    try {
      const glossary = $("glossary")
        .value.split("\n")
        .filter((x) => x.trim())
        .map((line) => {
          const [source, ...rest] = line.split("=");
          return { source: source.trim(), target: rest.join("=").trim() };
        });
      const spec = {
        model: $("mt").value,
        source: $("source").value,
        targets: selected(),
        segments: transcript.segments,
        glossary,
        batch_size: Number($("batch").value),
      };
      const { id } = await (
        await checked(
          await fetch(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(spec),
          }),
        )
      ).json();
      const jobs = historyList();
      jobs.unshift({
        id,
        label: [
          spec.model,
          new Date().toLocaleString(),
          spec.targets.length + " targets",
        ].join(" · "),
      });
      localStorage.setItem("eole.sub.jobs", JSON.stringify(jobs));
      historyList();
      $("message").textContent = "Job saved on this server.";
      refresh();
    } catch (e) {
      report(e);
    } finally {
      count();
    }
  };
  for (const action of ["resume", "pause"])
    $(action).onclick = async () => {
      try {
        await checked(await fetch(url() + "/" + action, { method: "POST" }));
        refresh();
      } catch (e) {
        report(e);
      }
    };
  $("delete").onclick = async () => {
    if (!confirm("Delete this saved job and its subtitle tracks?")) return;
    const id = key();
    try {
      const response = await fetch(url(), { method: "DELETE" });
      if (response.status !== 404) await checked(response);
      localStorage.setItem(
        "eole.sub.jobs",
        JSON.stringify(historyList().filter((j) => j.id !== id)),
      );
      historyList();
      refresh();
    } catch (e) {
      report(e);
    }
  };
  $("zip").onclick = () => {
    location.href = url() + "/download";
  };
  historyList();
  refresh();

  window.addEventListener("eole:state", ({ detail }) => {
    const choices = detail.models.filter((m) => m.audio);
    const model = EoleUI.chooseModel(
      detail,
      "audio",
      choices,
      $("model").value,
    );
    const previous = $("model").value;
    if (
      JSON.stringify(choices.map((m) => m.id)) !==
      JSON.stringify(speechModels.map((m) => m.id))
    ) {
      $("model").replaceChildren(...choices.map((m) => new Option(m.id, m.id)));
    }
    speechModels = choices;
    $("model").value = model;
    if (previous !== model) resetTimings();
    $("go").disabled = !model || !!controller;
    if (!model)
      $("status").textContent =
        "Start with recipes/ui/serve-subtitles.yaml to use Cohere Transcribe 2 Nano.";
  });
  async function checked(response) {
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw Error(
        typeof body.detail === "string"
          ? body.detail
          : "Request failed (" + response.status + ")",
      );
    }
    return response;
  }
  function save(blob, name) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  }
  function timestamp(seconds, format) {
    const t = Math.round(seconds * 1000),
      pad = (n) => String(Math.floor(n)).padStart(2, "0");
    return (
      [pad(t / 3600000), pad((t / 60000) % 60), pad((t / 1000) % 60)].join(
        ":",
      ) +
      (format === "srt" ? "," : ".") +
      String(t % 1000).padStart(3, "0")
    );
  }
  function render(cues, format) {
    return (
      (format === "vtt" ? "WEBVTT\n\n" : "") +
      cues
        .map((c, i) =>
          [
            i + 1,
            timestamp(c.start, format) + " --> " + timestamp(c.end, format),
            EoleUI.subtitleText(c.text.trim().replace(/\s+/g, " "), format),
          ].join("\n"),
        )
        .join("\n\n") +
      "\n"
    );
  }
  for (const fmt of ["srt", "vtt", "json"])
    $(fmt).onclick = () =>
      save(
        new Blob([
          fmt === "json"
            ? JSON.stringify(transcript)
            : render(transcript.segments, fmt),
        ]),
        "original." + fmt,
      );
  $("file").onchange = () => {
    $("url").value = "";
  };
  $("url").oninput = () => {
    $("file").value = "";
  };
  $("stop").onclick = () => controller?.abort();
  $("go").onclick = async () => {
    controller = new AbortController();
    const signal = controller.signal;
    $("go").disabled = true;
    $("stop").hidden = false;
    try {
      let input = $("file").files[0];
      const url = $("url").value.trim();
      if (url) {
        $("status").textContent = "Importing media…";
        input = await (
          await checked(
            await fetch("/ui/subtitles/import", {
              method: "POST",
              headers: { "X-Media-URL": new URL(url).href },
              signal,
            }),
          )
        ).blob();
      }
      if (!input || input.size > 1024 ** 3)
        throw Error("Choose media up to 1 GiB.");
      $("status").textContent = "Extracting audio and transcribing…";
      const params = new URLSearchParams({
        model: $("model").value,
        language: $("lang").value.trim(),
        vad: $("vad").value,
        words: $("words").checked,
      });
      const response = await checked(
        await fetch("/ui/subtitles/transcribe?" + params, {
          method: "POST",
          body: input,
          signal,
        }),
      );
      transcript = await response.json();
      media = input;
      count();
      $("message").textContent = "";
      $("text").textContent = render(transcript.segments, "srt");
      $("results").hidden = false;
      $("status").textContent =
        transcript.segments.length +
        (transcript.segments.length === 1 ? " cue" : " cues");
    } catch (e) {
      $("status").textContent = signal.aborted ? "Cancelled" : e.message;
    } finally {
      controller = null;
      $("go").disabled = false;
      $("stop").hidden = true;
    }
  };
})();
