"use strict";
window.EoleCues = (() => {
  const length = (s) => Array.from(s).length;
  function lines(text, width) {
    const parts = Array.from(
      new Intl.Segmenter(undefined, { granularity: "word" }).segment(
        text.trim().replace(/\s+/gu, " "),
      ),
      (x) => x.segment,
    );
    const result = [];
    let line = "";
    for (const part of parts) {
      if (line.trim() && length(line + part) > width) {
        result.push(line.trim());
        line = "";
      }
      if (line || part.trim()) line += part;
    }
    if (line.trim()) result.push(line.trim());
    return result;
  }
  function warnings(cue, { width, minimum, maximum, speed }) {
    const duration = cue.end - cue.start,
      rows = cue.text.split("\n");
    const issues = [];
    if (duration < minimum) issues.push("Short");
    if (duration > maximum) issues.push("Long");
    if (rows.length > 2 || rows.some((l) => length(l) > width))
      issues.push("Line length");
    if (length(cue.text) / duration > speed) issues.push("Fast");
    return issues;
  }
  function split(cue, words, limits) {
    const { width, maximum, minimum } = limits;
    const text = cue.text.trim().replace(/\s+/gu, " ");
    const marks = new Map();
    let offset = 0;
    for (const word of words) {
      const token = word.text.trim();
      const i = text.indexOf(token, offset);
      if (i < 0 || !token) continue;
      offset = i + token.length;
      marks.set(offset, word.end);
    }
    const rows = lines(text, width);
    const groups = [];
    let cursor = 0,
      last = cue.start;
    const endAt = (pos) =>
      marks.get(pos) ?? cue.start + ((cue.end - cue.start) * pos) / text.length;
    for (let i = 0; i < rows.length;) {
      const pos = text.indexOf(rows[i], cursor);
      let stop = pos + rows[i].length;
      let value = rows[i++];
      if (i < rows.length && !/[.!?。！？]$/u.test(value)) {
        const next = text.indexOf(rows[i], stop) + rows[i].length;
        // Leave two lines together when a lone final word would flash by.
        const orphan = i + 2 === rows.length && cue.end - endAt(next) < minimum;
        if (
          (!orphan && endAt(next) - last <= maximum) ||
          endAt(stop) - last < minimum
        ) {
          value += "\n" + rows[i++];
          stop = next;
        }
      }
      const remaining = Math.ceil((rows.length - i) / 2);
      let end = i === rows.length ? cue.end : endAt(stop);
      if (remaining && cue.end - last >= minimum * (remaining + 1)) {
        end = Math.min(
          cue.end - minimum * remaining,
          Math.max(last + minimum, end),
        );
      }
      if (remaining) end = Math.round(end * 1000) / 1000;
      if (end <= last || end > cue.end || (end === cue.end && i < rows.length))
        return [cue];
      groups.push({ text: value, start: last, end });
      last = end;
      cursor = stop;
    }
    return groups;
  }
  function segment(cues, words, limits) {
    let index = 0;
    return cues.flatMap((cue) => {
      const aligned = [];
      while (index < words.length && words[index].start < cue.end) {
        const word = words[index++];
        if (word.end > cue.start) aligned.push(word);
      }
      return split(cue, aligned, limits);
    });
  }
  return { lines, segment, warnings };
})();
