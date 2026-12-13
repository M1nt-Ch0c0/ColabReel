"""Run the actual swap hooks on CPU. Only allocation, streams and events are emulated."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from draw_studio.colab.h3_execution import BlockSwap, extra_blocks, copy_overlap
from draw_studio.colab.h3_runner import run
from draw_studio.colab.memory_planner import H3Shape, Resources, choose_plan


GIB = 1024 ** 3


def test_extra_blocks_respects_reserved_high_water_and_buffer_margin():
    assert extra_blocks(4.201, 34.746, 34.746, 1.202, 3.5, 8) == 0
    assert extra_blocks(10, 10, 15, 1, 3.5, 8) == 1
    assert extra_blocks(10, 10, 16, 1, 3.5, 8) == 0
    assert extra_blocks(10, 10, 10, 1, 3.5, 2) == 2
    assert extra_blocks(10, 10, 10, 1, 3.5, -1) == 0


class Stream:
    def query(self):
        return True

    def wait_event(self, ev):
        assert ev is not None

    def record_event(self, ev=None):
        return self

    def elapsed_time(self, other):
        return 1.

    def wait_stream(self, stream):
        pass

    def synchronize(self):
        pass


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList(nn.Linear(8, 8) for _ in range(9))
        for layer in self.transformer_blocks:
            layer.register_buffer("example", torch.ones(5))

    def forward(self, x):
        for layer in self.transformer_blocks:
            x = layer(x)
        return x


def test_copy_overlap_counts_boundaries_and_gaps():
    epoch = SimpleNamespace(elapsed_time=lambda t: t)
    measured = copy_overlap(epoch, [(0, 2), (3, 7), (8, 12)], [(0, 1), (2, 4), (5, 10)])
    assert measured == dict(copy_ms=10, overlapped_ms=6, overlap=.6)


@pytest.mark.parametrize("case", ["limited", "budget", "pressure", "shape", "oom", "exception", "no_room",
                                  "hidden", "inflight"])
@torch.inference_mode()
def test_swaps_reuse_release_and_restore_cpu_storage(case, monkeypatch):
    model = Model()
    inputs = [torch.randn(2 if i != 5 or case != "shape" else 3, 8) for i in range(7)]
    expected = [model(x) for x in inputs]
    storage = [t.data_ptr() for t in model.state_dict().values()]
    block = sum(t.nbytes for t in model.transformer_blocks[0].state_dict().values())
    free = 12 * GIB
    cuda = SimpleNamespace(Stream=Stream, current_stream=Stream, stream=lambda s: nullcontext(),
                           Event=lambda **kw: Stream(), synchronize=lambda: None, mem_get_info=lambda: (free, 12 * GIB),
                           memory_reserved=lambda: GIB, max_memory_reserved=lambda: GIB,
                           max_memory_allocated=lambda: GIB)
    to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda t, device: t.clone() if device == "cuda" else to(t, device))
    def allocate(t, **kw):
        if case == "oom" and swap.passes == 2 and len(swap.growth) == 1:
            raise torch.OutOfMemoryError("optional allocation")
        return torch.empty_like(t)
    fake = SimpleNamespace(cuda=cuda, empty_like=allocate, is_tensor=torch.is_tensor, OutOfMemoryError=torch.OutOfMemoryError)
    cap = 1. if case == "no_room" else 1. + block * 2.5 / GIB if case == "budget" else 8.
    swap = BlockSwap(model, 2, fake, reserve_gib=3.5, max_extra=3, peak_gib=cap)
    if case == "inflight":
        monkeypatch.setattr(Stream, "query", lambda self: False)
    if case == "hidden":
        monkeypatch.setattr("draw_studio.colab.h3_execution.copy_overlap", lambda *a: dict(overlap=.95))
    for _ in range(2):
        swap.last_transfer = 0
        free = 10 * GIB
        swap.enter()
        try:
            for i, x in enumerate(inputs):
                if case == "exception" and i == 4:
                    with pytest.raises(RuntimeError):
                        model(torch.ones(1, 4))
                    break
                if case == "pressure" and i == 5:
                    free = 3 * GIB
                assert torch.equal(expected[i], model(x=x))
                count = 2 if case == "budget" else 3
                if i < 2 or case in ("oom", "no_room", "hidden", "inflight") or (i >= 5 and case in ("pressure", "shape")):
                    count = 0
                assert swap.promoted == count
        finally:
            swap.leave()
        if case != "exception":
            assert swap.last_transfer + swap.timing["saved_h2d_bytes"] == block * (2 + 7 * len(inputs))
        assert swap.timing["extra_released"] == (case in ("pressure", "shape", "exception"))
        assert [t.data_ptr() for t in model.state_dict().values()] == storage
        assert all(not m._forward_pre_hooks and not m._forward_hooks for m in model.modules())
        assert not swap.growth and not swap.slots


def test_shadow_denoise_cannot_report_an_unknown_total_or_stale_eta():
    from draw_studio.generation.studio import _h3_progress
    event = dict(event="heartbeat", stage="denoise.denoise", forwards_finished=4, eta_remaining_s=500)
    assert _h3_progress(event, 0) == dict(label="H3 去噪", pct=None, detail="已完成 4 轮", rate="")
    assert _h3_progress(dict(event, stage="denoise.prepare_layout"), 39)["label"] == "H3 准备去噪"


@pytest.mark.parametrize("pending", [True, False])
def test_promoted_oom_retries_static_before_excluding_plan(capsys, pending):
    shape = H3Shape(1280, 768, 345, 40, workflow="t2va", text=851)
    hw = Resources(38.95, 79.29, 204)
    cache = dict(h3_failed={"test": set()}, h3_observations=[])
    calls = []

    def invoke(job, token, *, attempt):
        attempt.bucket, attempt.step_bucket, attempt.cache_state = "test", "steps", "checkpoint"
        attempt.plan = choose_plan(shape, hw, retry=0 if attempt.static_retry else attempt.index,
                                   rejected=attempt.rejected, stage_limits=attempt.stage_limits)
        swap = SimpleNamespace(active=True, promoted=0 if pending or calls else 2,
                               growth=[object()] if pending and not calls else [], timing={})
        cache["h3_layout"] = SimpleNamespace(swap=swap)
        calls.append((attempt.static_retry, attempt.plan["signature"], job["seed"]))
        with attempt.trace.stage("denoise.denoise"):
            if attempt.index < 2:
                raise torch.OutOfMemoryError("injected")
    worker = SimpleNamespace(_CACHE=cache, _run_video_job=invoke, _clear_cache=lambda: cache.pop("h3_layout"))
    run(worker, dict(offload_mode="auto", seed=10), None)
    assert calls[0] == (False, "bf16/disk/partial/8/0", 10)
    assert calls[1] == (True, calls[0][1], 10)
    assert calls[2][1] != calls[0][1] and not calls[2][0] and calls[2][2] == 10
    assert cache["h3_failed"]["test"] == {calls[0][1]}
    assert '"event":"promotion_oom"' in capsys.readouterr().out
