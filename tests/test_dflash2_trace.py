"""Trace attribution uses launch correlations and activity unions, independent of CUDA."""

import sqlite3

import pytest

from recipes.qwen38.dflash2_trace import PREFIX, REQUEST, summarize


THREAD = (1 << 24) | 2
PID = 1 << 24


@pytest.fixture
def trace():
    with sqlite3.connect(":memory:") as connection:
        connection.executescript(
            """
            CREATE TABLE StringIds(id, value);
            CREATE TABLE NVTX_EVENTS(start, end, globalTid, text, textId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start, globalTid, correlationId, nameId);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(
                start, end, globalPid, deviceId, contextId, correlationId, graphNodeId
            );
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY AS SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL;
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMSET AS SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL;
            """
        )
        yield connection


def test_cycle_metrics_correlate_async_launches_and_merge_activity(trace):
    trace.executemany("INSERT INTO StringIds VALUES (?,?)", [(1, REQUEST), (2, "cudaGraphLaunch_v10000")])
    trace.executemany(
        "INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)",
        [
            (0, 9, THREAD, PREFIX + "round", None),  # Outside the measured request.
            (10, 70, THREAD, None, 1),
            (12, 31, THREAD, PREFIX + "round", None),
            (14, 18, THREAD, PREFIX + "draft", None),
            (20, 25, THREAD, PREFIX + "verify", None),
            (35, 44, THREAD, PREFIX + "round", None),
        ],
    )
    trace.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)",
        [(3, THREAD, 1, None), (15, THREAD, 2, 2), (21, THREAD, 3, None), (37, THREAD, 4, None)],
    )
    trace.executemany(
        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)",
        [
            (90, 100, PID, 0, 1, 1, None),
            (100, 120, PID, 0, 1, 2, 11),
            (110, 125, PID, 0, 1, 2, 12),
            (135, 140, PID, 0, 1, 3, None),
            (155, 163, PID, 0, 1, 4, None),
            (125, 165, PID * 2, 0, 2, 3, None),  # Another process with the same correlation ID.
        ],
    )
    trace.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (125,129,?,0,1,3,NULL)", (PID,))
    trace.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMSET VALUES (141,146,?,0,1,55,NULL)", (PID,))
    request = summarize(trace)["requests"][0]
    first, second = request["cycles"]
    assert (first["elapsed_ns"], first["busy_ns"], first["idle_ns"]) == (40, 34, 6)
    assert first["gaps"] == {"count": 1, "p50_ns": 6, "p95_ns": 6, "max_ns": 6}
    assert first["largest_gap"] == {"start_ns": 129, "end_ns": 135}
    assert first["kernel_count"] == 3
    assert first["phases"]["draft"] == {"kernel_count": 2, "kernel_busy_ns": 25}
    assert first["phases"]["verify"] == {"kernel_count": 1, "kernel_busy_ns": 5}
    assert first["since_previous_cycle"] is None
    between = second["since_previous_cycle"]
    assert (between["elapsed_ns"], between["busy_ns"], between["idle_ns"]) == (15, 5, 10)
    assert between["gaps"]["max_ns"] == 9
    assert request["cycle_idle_ns"]["p50_ns"] == 3


def test_trace_requires_measured_request_markers(trace):
    with pytest.raises(ValueError, match="No measured request ranges"):
        summarize(trace)


def test_trace_rejects_graph_launch_without_node_activities(trace):
    trace.execute("INSERT INTO StringIds VALUES (1,'cudaGraphLaunch_v10000')")
    trace.executemany(
        "INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)",
        [(1, 10, THREAD, REQUEST, None), (2, 9, THREAD, PREFIX + "round", None)],
    )
    trace.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (3,?,2,1)", (THREAD,))
    with pytest.raises(ValueError, match="graph launch has no node activities"):
        summarize(trace)
