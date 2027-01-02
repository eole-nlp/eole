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
