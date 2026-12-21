"""Marlin's eight-slot decode layout, including repeated expert assignments."""

import pytest
import torch

from eole.modules.moe.moe_quant_utils import _moe_align_block_size
from eole.ops import _CPP_OPS_AVAILABLE

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or not _CPP_OPS_AVAILABLE, reason="requires CUDA and the Eole extension"
    ),
]


def check_layout(outputs, routes, experts):
    sorted_ids, expert_ids, padded = outputs
    active = sorted(set(routes))
    expected = []
    for expert in active:
        indices = [i for i, value in enumerate(routes) if value == expert]
        expected.extend(indices + [len(routes)] * (8 - len(indices)))
    assert padded.item() == len(expected)
    assert expert_ids[: len(active)].tolist() == active
    capacity = len(routes) + 7 * experts
    assert sorted_ids.tolist() == expected + [len(routes)] * (capacity - len(expected))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    ("experts", "routes"),
    [(1, [0]), (64, [37, 0, 63, 9]), (3, [2, 0, 2, 0, 1, 0, 2]), (1, [0] * 8), (1024, [1023, 0] * 4)],
)
def test_decode_routing(dtype, experts, routes):
    # A row sliced from a larger buffer need not have unit column stride.
    ids = torch.empty((1, 2 * len(routes)), device="cuda", dtype=dtype)[:, ::2]
    ids.copy_(torch.tensor(routes))
    check_layout(_moe_align_block_size(ids, 8, experts), routes, experts)


def test_decode_routing_graph_replay():
    ids = torch.zeros((1, 8), device="cuda", dtype=torch.int64)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = _moe_align_block_size(ids, 8, 64)
    for routes in ([8, 4, 28, 63, 0, 47, 42, 17], [9] * 8, [9, 0, 1, 9, 0, 1, 7, 5]):
        ids.copy_(torch.tensor(routes))
        graph.replay()
        check_layout(outputs, routes, 64)
