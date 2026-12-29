"use strict";
(() => {
  const buttons = document.querySelectorAll("[data-dictate]");
  const maxRecordingMs = 119000; // Leave room for codec padding below the two-minute limit.
  const mic = `<svg aria-hidden="true" width="16" height="16" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round">
    <rect x="7" y="1.5" width="6" height="10" rx="3" />
    <path d="M4 8.5a6 6 0 0 0 12 0M10 14.5v4M7.5 18.5h5" />
  </svg>`;
  let active = null;

  EoleUI.cancelDictation = (id) => {
    if (!active || (id && id !== active.target.id)) return;
    active.controller.abort();
    active.stop?.();
    reset(active);
  };
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) return;

  window.addEventListener("eole:state", ({ detail }) => {
    const id = detail.workspace?.models?.audio;
    const enabled = detail.models.some((m) => m.id === id && m.audio);
    if (!enabled) EoleUI.cancelDictation();
    for (const button of buttons) button.hidden = !enabled;
  });
  window.addEventListener("eole:view", () => EoleUI.cancelDictation());
  window.addEventListener("pagehide", () => EoleUI.cancelDictation());
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") EoleUI.cancelDictation();
  });

  function sampleHeight(analyser, samples) {
    analyser.getFloatTimeDomainData(samples);
    const power = samples.reduce((sum, x) => sum + x * x, 0) / samples.length;
    // Map -54 to -12 dBFS to the visible range, leaving silence as dots.
    const db = 10 * Math.log10(power);
    const level = Math.max(0, Math.min(1, (db + 54) / 42));
    return 2 + Math.round(16 * level);
  }

  function showWaveform(button, stream) {
    if (!window.AudioContext) return;
    const wave = document.createElement("span");
    wave.className = "dictation-wave";
    wave.setAttribute("aria-hidden", "true");
    let audio, timer;
    function close() {
      clearInterval(timer);
      wave.remove();
      audio?.close().catch(() => {});
    }
    try {
      audio = new window.AudioContext();
      const analyser = audio.createAnalyser();
      audio.createMediaStreamSource(stream).connect(analyser);
      const samples = new Float32Array(analyser.fftSize);
      const reduced = window.matchMedia(
        "(prefers-reduced-motion: reduce)",
      ).matches;
      const bars = Array.from({ length: reduced ? 1 : 15 }, () =>
        wave.appendChild(document.createElement("i")),
      );
      const heights = Array(bars.length).fill(2);
      if (audio.state === "suspended") audio.resume().catch(() => {});
      timer = setInterval(() => {
        if (audio.state !== "running") return wave.remove();
        if (!wave.isConnected) button.append(wave);
        heights.shift();
        heights.push(sampleHeight(analyser, samples));
        bars.forEach((bar, i) => (bar.style.height = `${heights[i]}px`));
      }, reduced ? 150 : 60);
      return close;
    } catch {
      // Recording still works when Web Audio is unavailable.
      close();
    }
  }

  function show(button, title, busy = false) {
    button.title = title;
    button.setAttribute("aria-label", title);
    button.disabled = busy;
    button.innerHTML = busy ? "…" : mic;
  }

  function reset(session) {
    if (active !== session) return;
    active = null;
    session.target.ariaBusy = "false";
    session.button.classList.remove("recording");
    show(session.button, session.label);
  }

  async function record(session) {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const { button, controller } = session;
    let recorder, timer, stopWaveform;
    session.stop = () => {
      session.stop = null;
      if (recorder?.state === "recording") recorder.stop();
      clearTimeout(timer);
      stopWaveform?.();
      stream.getTracks().forEach((track) => track.stop());
    };
    try {
      if (controller.signal.aborted) return;
      recorder = new MediaRecorder(stream);
      const chunks = [];
      await new Promise((resolve, reject) => {
        recorder.ondataavailable = ({ data }) => chunks.push(data);
        recorder.onstop = resolve;
        recorder.onerror = () => reject(new Error("Recording failed."));
        recorder.start();
        button.classList.add("recording");
        show(button, "Stop dictation");
        stopWaveform = showWaveform(button, stream);
        timer = setTimeout(session.stop, maxRecordingMs);
      });
      return new Blob(chunks, {
        type: chunks[0]?.type || recorder.mimeType || "application/octet-stream",
      });
    } finally {
      session.stop?.();
    }
  }

  async function transcribe(blob, signal) {
    if (!blob.size) throw new Error("The recording is empty.");
    const response = await fetch("/ui/transcribe", {
      method: "POST",
      body: blob,
      signal,
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.detail || "Transcription failed.");
    if (!body.text) throw new Error("No speech detected.");
    return body.text;
  }

  function appendTranscript(target, text) {
    const separator = /\S$/.test(target.value) ? " " : "";
    const draft = target.value + separator + text;
    if (target.maxLength >= 0 && draft.length > target.maxLength)
      throw new Error("The transcript would exceed the text limit.");
    target.value = draft;
    target.dispatchEvent(new Event("input", { bubbles: true }));
    target.focus();
  }

  for (const button of buttons) {
    const target = document.getElementById(button.dataset.dictate);
    const label = button.getAttribute("aria-label");
    show(button, label);
    button.onclick = async () => {
      if (active) {
        if (active.target === target) active.stop?.();
        return;
      }
      if (target.disabled) return toast("Wait for the current job to finish.");
      const session = { button, target, label, controller: new AbortController() };
      const { signal } = session.controller;
      active = session;
      target.ariaBusy = "true";
      show(button, "Waiting for microphone…", true);
      try {
        const blob = await record(session);
        if (signal.aborted) return;
        button.classList.remove("recording");
        show(button, "Transcribing…", true);
        const text = await transcribe(blob, signal);
        if (!signal.aborted && !target.disabled) appendTranscript(target, text);
      } catch (error) {
        if (!signal.aborted) toast(error.message);
      } finally {
        reset(session);
      }
    };
  }
})();
