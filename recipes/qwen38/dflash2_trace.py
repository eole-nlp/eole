"""Summarize measured DFlash2 rounds from an Nsight Systems SQLite export."""

import argparse
from bisect import bisect_left, bisect_right
from contextlib import closing
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
import sqlite3
from statistics import median


REQUEST = "eole.dflash2.measured_request"
PREFIX = "eole.speculation."
PHASES = ("draft", "verify", "commit")
# Nsight packs the OS tid into the low 24 bits of globalTid.
PROCESS_MASK = ~((1 << 24) - 1)


@dataclass(frozen=True)
class Range:
    start: int
    end: int
    thread: int
    name: str


@dataclass(frozen=True)
class Activity:
    start: int
    end: int
    scope: tuple
    correlation: int
    kind: str
    graph_node: int | None


def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def distribution(values):
    if not values:
        return {"count": 0, "p50_ns": None, "p95_ns": None, "max_ns": None}
    values = sorted(values)
    return {
        "count": len(values),
        "p50_ns": median(values),
        "p95_ns": values[ceil(0.95 * len(values)) - 1],
        "max_ns": values[-1],
    }


class Timeline:
    """Union of recorded kernel, copy and memset intervals in one CUDA context."""

    def __init__(self, activity):
        self.intervals = merge_intervals((event.start, event.end) for event in activity)
        self.ends = [end for _, end in self.intervals]

    def metrics(self, start, end):
        end = max(start, end)
        cursor = start
        gaps = []
        largest_gap = None
        for index in range(bisect_right(self.ends, start), len(self.intervals)):
            left, right = self.intervals[index]
            if left >= end:
                break
            if left > cursor:
                gaps.append((cursor, left))
            cursor = min(end, right)
        if cursor < end:
            gaps.append((cursor, end))
        if gaps:
            left, right = max(gaps, key=lambda gap: gap[1] - gap[0])
            largest_gap = {"start_ns": left, "end_ns": right}
        durations = [right - left for left, right in gaps]
        idle = sum(durations)
        return {
            "elapsed_ns": end - start,
            "busy_ns": end - start - idle,
            "idle_ns": idle,
            "gaps": distribution(durations),
            "largest_gap": largest_gap,
        }


def read_trace(connection):
    tables = {name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    required = {"NVTX_EVENTS", "StringIds", "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_RUNTIME"}
    if missing := required - tables:
        raise ValueError(f"Trace lacks {', '.join(sorted(missing))}; capture with --trace=cuda,nvtx.")
    ranges = [
        Range(*row)
        for row in connection.execute(
            """SELECT n.start, n.end, n.globalTid, coalesce(n.text, s.value)
               FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
               WHERE n.end > n.start
                 AND (coalesce(n.text, s.value) = ? OR coalesce(n.text, s.value) LIKE ?)
               ORDER BY n.start""",
            (REQUEST, PREFIX + "%"),
        )
    ]
    cuda_calls = connection.execute(
        """SELECT r.start, r.globalTid, r.correlationId, s.value
           FROM CUPTI_ACTIVITY_KIND_RUNTIME r LEFT JOIN StringIds s ON r.nameId = s.id
           ORDER BY r.start"""
    ).fetchall()
    activity = []
    for kind in ("kernel", "memcpy", "memset"):
        table = "CUPTI_ACTIVITY_KIND_" + kind.upper()
        if table in tables:
            activity.extend(
                Activity(start, end, (pid, device, context), correlation, kind, graph_node)
                for start, end, pid, device, context, correlation, graph_node in connection.execute(
                    f"SELECT start, end, globalPid, deviceId, contextId, correlationId, graphNodeId FROM {table}"
                )
            )
    return ranges, cuda_calls, activity


def summarize(connection):
    ranges, cuda_calls, activity = read_trace(connection)
    requests = [r for r in ranges if r.name == REQUEST]
    if not requests:
        raise ValueError("No measured request ranges found; run DFlash2 with --trace-cycles.")

    by_correlation = {}
    for entry in activity:
        if entry.correlation is not None:
            by_correlation.setdefault((entry.scope[0], entry.correlation), []).append(entry)
    call_starts = [start for start, _, _, _ in cuda_calls]

    def launched_in(annotation):
        low = bisect_left(call_starts, annotation.start)
        high = bisect_left(call_starts, annotation.end)
        activity_in_range = set()
        for _, thread, correlation, name in cuda_calls[low:high]:
            if thread != annotation.thread:
                continue
            events = by_correlation.get((thread & PROCESS_MASK, correlation), ())
            if name and "GraphLaunch" in name and not any(entry.graph_node for entry in events):
                raise ValueError("A graph launch has no node activities; capture with --cuda-graph-trace=node.")
            activity_in_range.update(events)
        return activity_in_range

    def inside(child, parent):
        return child.thread == parent.thread and parent.start <= child.start < child.end <= parent.end

    output = []
    for request in requests:
        marked = [r for r in ranges if r.name != REQUEST and inside(r, request)]
        rounds = [r for r in marked if r.name == PREFIX + "round"]
        attributed = [launched_in(r) for r in rounds]
        if not attributed or not all(attributed):
            raise ValueError("A measured request has missing round activities; capture with --cuda-graph-trace=node.")
        scopes = {entry.scope for events in attributed for entry in events}
        if len(scopes) != 1:
            raise ValueError("Expected measured rounds to use one process, GPU and CUDA context.")
        (scope,) = scopes
        timeline = Timeline(entry for entry in activity if entry.scope == scope)
        previous_end = None
        cycles = []
        for index, (round_range, events) in enumerate(zip(rounds, attributed, strict=True), 1):
            start = min(event.start for event in events)
            end = max(event.end for event in events)
            phases = {}
            for phase in PHASES:
                phase_events = {
                    entry
                    for marker in marked
                    if marker.name == PREFIX + phase and inside(marker, round_range)
                    for entry in launched_in(marker)
                    if entry.scope == scope
                }
                if phase_events:
                    phases[phase] = {
                        "kernel_count": sum(e.kind == "kernel" for e in phase_events),
                        "kernel_busy_ns": sum(
                            right - left
                            for left, right in merge_intervals(
                                (e.start, e.end) for e in phase_events if e.kind == "kernel"
                            )
                        ),
                    }
            cycles.append(
                {
                    "cycle": index,
                    "gpu_start_ns": start,
                    "gpu_end_ns": end,
                    "kernel_count": sum(e.kind == "kernel" for e in events),
                    **timeline.metrics(start, end),
                    "since_previous_cycle": None if previous_end is None else timeline.metrics(previous_end, start),
                    "phases": phases,
                }
            )
            previous_end = max(previous_end or end, end)
        output.append(
            {
                "device_id": scope[1],
                "context_id": scope[2],
                "cycles": cycles,
                "cycle_idle_ns": distribution([cycle["idle_ns"] for cycle in cycles]),
                "between_cycle_idle_ns": distribution(
                    [cycle["since_previous_cycle"]["idle_ns"] for cycle in cycles[1:]]
                ),
            }
        )
    return {"schema_version": 1, "scope": "recorded device activity in the measured CUDA context", "requests": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="SQLite export from nsys export --type sqlite")
    parser.add_argument("--benchmark-report", type=Path, help="JSON from the same --trace-cycles run")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report file")
    args = parser.parse_args()
    try:
        with closing(sqlite3.connect(f"{args.trace.resolve().as_uri()}?mode=ro", uri=True)) as connection:
            report = summarize(connection)
        if args.benchmark_report:
            benchmark = json.loads(args.benchmark_report.read_text())
            repetitions = benchmark.get("timing", {}).get("repetitions", [])
            if not benchmark.get("runtime", {}).get("nvtx_cycles") or len(repetitions) != len(report["requests"]):
                raise ValueError("Expected the --trace-cycles benchmark JSON with one repetition per measured request.")
            report = {**benchmark, "gpu_trace": report}
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"Could not summarize DFlash2 trace: {error}\n")


if __name__ == "__main__":
    main()
