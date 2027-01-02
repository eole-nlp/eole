"use strict";
(() => {
  const $ = (name) => document.getElementById("sub-" + name);
  let transcript, controller;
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
    $("count").textContent =
      selected().length + (selected().length === 1 ? " target" : " targets");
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
        state.done.length +
          (state.done.length === 1
            ? " language complete"
            : " languages complete"),
        (state.count || 0) +
          " / " +
          (state.total || 0) +
          (state.total === 1 ? " cue" : " cues"),
        ...Object.entries(state.errors).map(([l, e]) => l + " — " + e),
      ]
        .filter(Boolean)
        .join(" · ");
      const language = $("track").value;
      $("track").replaceChildren(...state.done.map((l) => new Option(l, l)));
      if (state.done.includes(language)) $("track").value = language;
      $("open").disabled = !state.done.length;
      $("zip").disabled = !state.done.length;
      $("resume").hidden = active || state.status === "complete";
      $("pause").hidden = !active;
      $("delete").disabled = active;
      if (active) timer = setTimeout(refresh, 1200);
    } catch (e) {
      report(e);
    }
  }
  let reviewVersion = 0;
  function switchJob() {
    if (track && track.jobId !== key()) {
      if (!canLeave()) {
        $("history").value = track.jobId;
        return;
      }
      clearReview();
    }
    // A previous job's track request may still be in flight.
    reviewVersion++;
    $("track").replaceChildren();
    $("open").disabled = true;
    $("zip").disabled = true;
    return refresh();
  }
  $("history").onchange = switchJob;
  $("translate").onclick = async () => {
    if (!valid(transcript.segments)) return;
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
        use_context: $("context").checked,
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
          spec.targets.length +
            (spec.targets.length === 1 ? " target" : " targets"),
        ].join(" · "),
      });
      localStorage.setItem("eole.sub.jobs", JSON.stringify(jobs));
      historyList();
      $("message").textContent = "Job saved on this server.";
      switchJob();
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
    if (!canLeave()) return;
    if (track) clearReview();
    reviewVersion++;
    const id = key();
    try {
      const response = await fetch(url(), { method: "DELETE" });
      if (response.status !== 404) await checked(response);
      localStorage.setItem(
        "eole.sub.jobs",
        JSON.stringify(historyList().filter((j) => j.id !== id)),
      );
      historyList();
      switchJob();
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
            EoleUI.subtitleText(
              c.text
                .split(/\r?\n/)
                .map((x) => x.trim())
                .filter(Boolean)
                .join("\n"),
              format,
            ),
          ].join("\n"),
        )
        .join("\n\n") +
      "\n"
    );
  }
  let track,
    dirty = false,
    active = -1;
  const player = $("player");
  const current = () => track?.cues || transcript.segments;
  const limits = () => ({
    width: +$("width").value,
    minimum: +$("min").value,
    maximum: +$("max").value,
    speed: +$("speed").value,
  });
  const notice = (message) => ($("notice").textContent = message);
  function valid(cues) {
    let last = 0;
    for (const { text, start, end } of cues) {
      if (
        !text.trim() ||
        !Number.isFinite(start + end) ||
        start < last ||
        Math.round(start * 1000) >= Math.round(end * 1000) ||
        end > 14400
      ) {
        notice("Check blank text, overlapping cues and start/end times.");
        return false;
      }
      last = end;
    }
    return true;
  }
  function attach(file, original = null) {
    player.onloadedmetadata = () => {
      // Container duration can be shorter than the decoded samples (AAC padding).
      if (
        original &&
        transcript === original &&
        !track &&
        Number.isFinite(player.duration)
      ) {
        const last = original.segments.at(-1);
        const duration = Math.floor(player.duration * 1000) / 1000;
        if (last.start < duration && last.end > duration) {
          last.end = duration;
          display();
        }
      }
      if (!player.videoWidth)
        notice("Audio preview. Reconnect a local video for pictures.");
    };
    if (player.src) URL.revokeObjectURL(player.src);
    player.src = URL.createObjectURL(file);
    player.onerror = () =>
      notice("Preview unavailable. Reconnect a browser-compatible recording.");
  }
  $("reconnect").onchange = () => {
    const file = $("reconnect").files[0];
    if (file) attach(file);
  };
  function sync() {
    const cues = current(),
      t = player.currentTime;
    let lo = 0,
      hi = cues.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cues[mid].start <= t) lo = mid + 1;
      else hi = mid;
    }
    const index = lo && cues[lo - 1].end > t ? lo - 1 : -1;
    $("caption").textContent = cues[index]?.text || "";
    if (index === active) return;
    const rows = $("rows");
    rows.children[active]?.classList.remove("active");
    active = index;
    const row = rows.children[index];
    if (row) {
      row.classList.add("active");
      if (!rows.contains(document.activeElement)) {
        const delta =
          row.getBoundingClientRect().top - rows.getBoundingClientRect().top;
        if (delta < 0 || delta + row.offsetHeight > rows.clientHeight)
          rows.scrollTop += delta - 20;
      }
    }
  }
  player.ontimeupdate = () => {
    if (track || transcript) sync();
  };
  window.addEventListener("beforeunload", (event) => {
    if (dirty) {
      event.preventDefault();
      event.returnValue = true;
    }
  });
  function display() {
    $("results").hidden = false;
    $("original").hidden = !track || !transcript;
    $("commit").hidden = !track;
    $("title").textContent = track
      ? track.language + " subtitles"
      : "Original subtitles";
    $("hint").textContent = track
      ? "Edit the translation beside the saved original. Save to update the ZIP."
      : "Edit text or times before starting a new translation job.";
    const cues = current();
    active = -1;
    const fragment = document.createDocumentFragment();
    cues.forEach((cue, i) => {
      const row = document.createElement("div");
      row.className = "sub-cue";
      const header = document.createElement("header"),
        seek = document.createElement("button"),
        warning = document.createElement("small");
      const update = () => {
        seek.textContent = timestamp(cue.start, "vtt");
        warning.textContent = EoleCues.warnings(cue, limits()).join(" · ");
      };
      seek.onclick = () => {
        if (player.src) player.currentTime = cue.start;
        sync();
      };
      header.append(seek);
      if (!track)
        for (const prop of ["start", "end"]) {
          const field = document.createElement("input");
          field.type = "number";
          field.step = ".001";
          field.min = 0;
          field.value = cue[prop];
          field.setAttribute("aria-label", prop + " seconds");
          field.onchange = () => {
            const old = cue[prop];
            cue[prop] = field.valueAsNumber;
            if (!valid(cues)) {
              cue[prop] = old;
              field.value = old;
              return;
            }
            update();
            sync();
            notice("Timing updated for new jobs.");
          };
          header.append(field);
        }
      header.append(warning);
      update();
      const pair = document.createElement("div");
      pair.className = "sub-pair";
      for (const original of track ? [true, false] : [false]) {
        const label = document.createElement("label");
        label.textContent = original || !track ? "Original" : track.language;
        const field = document.createElement("textarea");
        field.dir = "auto";
        field.readOnly = original;
        field.value = original ? track.source[i].text : cue.text;
        field.oninput = () => {
          cue.text = field.value;
          dirty = !!track;
          notice(
            track ? "Unsaved translation" : "Original updated for new jobs.",
          );
          update();
          sync();
        };
        label.append(field);
        pair.append(label);
      }
      row.append(header, pair);
      fragment.append(row);
    });
    $("rows").replaceChildren(fragment);
    sync();
  }
  const canLeave = () =>
    !dirty || confirm("Discard unsaved translation edits?");
  function clearReview() {
    track = null;
    dirty = false;
    notice("");
    if (transcript) display();
    else {
      $("results").hidden = true;
      $("commit").hidden = true;
      $("rows").replaceChildren();
      $("caption").textContent = "";
      player.pause();
    }
  }
  $("original").onclick = () => {
    if (!canLeave()) return;
    reviewVersion++;
    clearReview();
  };
  $("open").onclick = async () => {
    if (!canLeave()) return;
    const jobId = key(),
      version = ++reviewVersion;
    const language = $("track").value,
      path = url() + "/track?language=" + encodeURIComponent(language);
    try {
      const data = await (await checked(await fetch(path))).json();
      if (version !== reviewVersion || jobId !== key()) return;
      track = {
        jobId,
        path,
        language,
        source: data.segments,
        cues: data.segments.map((c, i) => ({
          ...c,
          text: data.translations[i],
        })),
      };
      dirty = false;
      notice("");
      display();
      $("results").scrollIntoView({ block: "start" });
    } catch (e) {
      report(e);
    }
  };
  $("commit").onclick = async () => {
    if (!track || track.jobId !== key() || !valid(track.cues)) return;
    const snapshot = track,
      text = JSON.stringify(track.cues.map((c) => c.text));
    try {
      await checked(
        await fetch(track.path, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: text,
        }),
      );
      if (
        track === snapshot &&
        text === JSON.stringify(track.cues.map((c) => c.text))
      ) {
        dirty = false;
        notice("Translation saved.");
      }
    } catch (e) {
      notice(e.message);
    }
  };
  $("wrap").onclick = () => {
    const opts = limits();
    if (
      opts.minimum >= opts.maximum ||
      Array.from($("results").querySelectorAll("details input")).some(
        (el) => !el.value || !el.checkValidity(),
      )
    )
      return notice("Check the readability limits.");
    if (!valid(current())) return;
    if (track) {
      for (const cue of track.cues)
        cue.text = EoleCues.lines(cue.text, opts.width).join("\n");
      dirty = true;
      notice("Review flagged lines and save the translation.");
    } else {
      transcript.segments = EoleCues.segment(
        transcript.segments,
        transcript.words,
        opts,
      );
      notice("Review estimated times before translating.");
    }
    display();
  };
  for (const fmt of ["srt", "vtt", "json"])
    $(fmt).onclick = () => {
      if (!valid(current())) return;
      save(
        new Blob([
          fmt === "json"
            ? JSON.stringify(
                track
                  ? { segments: track.cues, language: track.language }
                  : transcript,
              )
            : render(current(), fmt),
        ]),
        (track?.language || "original") + "." + fmt,
      );
    };
  $("file").onchange = () => {
    $("url").value = "";
  };
  $("url").oninput = () => {
    $("file").value = "";
  };
  $("stop").onclick = () => controller?.abort();
  $("go").onclick = async () => {
    if (!canLeave()) return;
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
      reviewVersion++;
      // Cohere segments are decoding windows. Use word timings to create display cues.
      const speech = speechModels.find((m) => m.id === params.get("model"));
      if (speech?.speech?.words && transcript.words.length) {
        transcript.segments = EoleCues.segment(
          transcript.segments,
          transcript.words,
          limits(),
        );
      }
      track = null;
      dirty = false;
      attach(input, transcript);
      notice("");
      display();
      count();
      $("message").textContent = "";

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
