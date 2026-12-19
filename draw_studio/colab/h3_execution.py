"""Diffusers execution primitives for MiniMax-H3; each component has one migration owner."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from functools import wraps
import json
import math
from pathlib import Path
import shutil
import struct
import tempfile

if __package__:
    from .model_registry import DEFAULT_VIDEO_REPO
    from .memory_planner import collect_storage_bytes
else:
    from model_registry import DEFAULT_VIDEO_REPO
    from memory_planner import collect_storage_bytes


def parameter_bytes(module):
    """Count physical storage, including torchao backing tensors and shared/tied storage."""
    return sum(collect_storage_bytes(module).values())


def trim_conditioner(pipe):
    """H3 takes the prefix's pre-norm state and bypasses the vocabulary projection."""
    import torch
    encoder = pipe.text_encoder
    if type(encoder).__name__ != "Qwen3VLForConditionalGeneration":
        return False
    index = int(pipe.text_encoder_layer)
    layers = encoder.model.language_model.layers
    if index <= 0 or len(layers) <= index:
        raise ValueError("H3 编码器缺失所需的中间层")
    # Keep the following layer so hidden_states[index] retains upstream pre-norm semantics.
    del layers[index + 1:]
    encoder.lm_head = torch.nn.Identity()
    return True


def chunk_forward(forward, limit):
    @wraps(forward)
    def run(x, *args, **kwargs):
        if x.ndim != 3 or x.shape[1] <= limit:
            return forward(x, *args, **kwargs)
        out = None
        for start in range(0, x.shape[1], limit):
            part = forward(x[:, start:start + limit], *args, **kwargs)
            if out is None:
                out = part.new_empty((part.shape[0], x.shape[1], part.shape[2]))
            out[:, start:start + part.shape[1]].copy_(part)
            del part
        return out
    return run


@contextmanager
def replace_forward(module, replacement):
    had_instance_method = "forward" in vars(module)
    original = module.forward
    module.forward = replacement
    try:
        yield
    finally:
        if had_instance_method:
            module.forward = original
        else:
            del module.forward


@contextmanager
def capture_hidden(encoder, index, trace=None):
    """H3 consumes only hidden_states[index]; capture the input to decoder layer index."""
    base = encoder.model
    layers = base.language_model.layers
    if not 0 < index < len(layers):
        raise ValueError("H3 请求的预归一化隐藏层不可用")
    original = base.forward

    @wraps(original)
    def selected(*args, **kwargs):
        if not kwargs.get("output_hidden_states"):
            return original(*args, **kwargs)
        captured = []

        def receive(_module, args, kwargs):
            captured.append(args[0] if args else kwargs["hidden_states"])

        handle = layers[index].register_forward_pre_hook(receive, with_kwargs=True)
        try:
            if trace is not None and kwargs.get("input_ids") is not None:
                trace.emit("shape", stage="text_encoder", rows=int(kwargs["input_ids"].shape[-1]))
            output = original(*args, **dict(kwargs, output_hidden_states=False))
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError("未能唯一捕获 H3 的指定编码层")
        output.hidden_states = (None,) * index + (captured[0],)
        return output

    with replace_forward(base, selected):
        yield


@contextmanager
def activation_policy(pipe, denoiser, plan, trace):
    with ExitStack() as stack:
        if plan["capture"]:
            stack.enter_context(capture_hidden(pipe.text_encoder, int(pipe.text_encoder_layer), trace))
        chunk = plan["placement"]["chunk"]
        if chunk:
            for layer in pipe.text_encoder.model.language_model.layers:
                stack.enter_context(replace_forward(layer.mlp, chunk_forward(layer.mlp.forward, chunk)))
            for block in denoiser.transformer_blocks:
                stack.enter_context(replace_forward(block.ff, chunk_forward(block.ff.forward, chunk)))
        yield


_H3_LINEAR_WEIGHTS = {
    "text_encoder": {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                     "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"},
    "denoiser": {"attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.0.weight",
                 "ff.net.0.proj.weight", "ff.net.2.weight"},
}
_CHECKPOINT_ITEMSIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4}


def _checkpoint_storage(folder, role, last_encoder_layer):
    """Count indexed BF16 tensors and the exact storage of the portable INT8 recipe, without reading weights."""
    from safetensors import safe_open
    index = next(folder.glob("*.safetensors.index.json"), None)
    if index is None:
        return None
    names = json.loads(index.read_text())["weight_map"]
    if not isinstance(names, dict):
        return None
    shards = {}
    for name, file in names.items():
        if not isinstance(name, str) or not isinstance(file, str) or not file or Path(file).name != file:
            return None
        shards.setdefault(file, []).append(name)
    prefix = "model.language_model.layers." if role == "text_encoder" else "transformer_blocks."
    base = quant = 0
    blocks = {}
    for file, keys in shards.items():
        with safe_open(str(folder / file), framework="pt", device="cpu") as weights:
            for name in keys:
                block, _, suffix = name[len(prefix):].partition(".") if name.startswith(prefix) else ("", "", "")
                if role == "text_encoder" and last_encoder_layer is not None:
                    if name.startswith("lm_head.") or (block.isdigit() and int(block) > last_encoder_layer):
                        continue
                view = weights.get_slice(name)
                # Keep floating-point exceptions at their source width when the loader may retain them.
                dtype = view.get_dtype()
                itemsize = _CHECKPOINT_ITEMSIZE.get(dtype)
                if itemsize is None:
                    return None
                shape = view.get_shape()
                elements = math.prod(shape)
                size = elements * itemsize
                reduced = size
                if (block.isdigit() and len(shape) == 2 and suffix in _H3_LINEAR_WEIGHTS[role]
                        and dtype.startswith(("F", "BF"))):
                    reduced = elements + 4 * shape[0]
                base += size
                quant += reduced
                if block.isdigit():
                    prior = blocks.get(block, (0, 0))
                    blocks[block] = (prior[0] + size, prior[1] + reduced)
    if not blocks:
        return None
    return (base, max(v[0] for v in blocks.values())), (quant, max(v[1] for v in blocks.values()))


def checkpoint_profiles(root, workflow, backend, last_encoder_layer=None):
    """Return storage estimates by precision. Native quant formats keep a BF16 upper estimate until loaded."""
    try:
        from safetensors import SafetensorError
    except ImportError:
        return {}
    den = "transformer_ref" if workflow == "ref2va" else "transformer"
    result = {q: {} for q in ("bf16", "int8_encoder", "int8_denoiser", "int8_both")}
    for folder, role in (("text_encoder", "text_encoder"), (den, "denoiser")):
        try:
            sizes = _checkpoint_storage(root / folder, role, last_encoder_layer)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, SafetensorError):
            sizes = None
        if sizes is None:
            continue
        for precision, values in result.items():
            selected = precision in (("int8_encoder", "int8_both") if role == "text_encoder" else ("int8_denoiser", "int8_both"))
            size, block = sizes[int(selected and backend == "pytorch_int8")]
            values[role] = size / 1024 ** 3
            if role == "denoiser":
                values["block"] = block / 1024 ** 3
    return {q: values for q, values in result.items() if values}


def quantize_linear_weights(module, role, torch):
    """Portable per-output-channel INT8. Only replace known H3/Qwen plain linear call sites."""
    from torch import nn
    from torch.nn import functional as F

    class Int8Linear(nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.in_features, self.out_features = linear.in_features, linear.out_features
            weight = linear.weight.detach()
            q = torch.empty_like(weight, dtype=torch.int8)
            scale = torch.empty((len(weight), 1), dtype=torch.float32, device=weight.device)
            # Bound the conversion workspace to a slice of one matrix.
            block = max(1, (8 * 1024 ** 2) // (4 * self.in_features))
            for pos in range(0, len(weight), block):
                sub = weight[pos:pos + block].float()
                a = sub.abs().amax(dim=1, keepdim=True).clamp_min_(1e-12).div_(127)
                scale[pos:pos + block].copy_(a)
                q[pos:pos + block].copy_(sub.div(a).round_().clamp_(-127, 127))
            # Group streaming owns parameters by identity. Keep q/scales visible to that API.
            self.qweight = nn.Parameter(q, requires_grad=False)
            self.scales = nn.Parameter(scale, requires_grad=False)
            self.bias = linear.bias

        def forward(self, inputs):
            weight = self.qweight.to(dtype=inputs.dtype)
            weight.mul_(self.scales.to(dtype=inputs.dtype))
            bias = self.bias.to(dtype=inputs.dtype) if self.bias is not None else None
            return F.linear(inputs, weight, bias)

    target = module.model.language_model.layers if role == "text_encoder" else module.transformer_blocks
    count = 0
    def visit(parent, prefix):
        nonlocal count
        for name, child in list(parent.named_children()):
            key = (prefix + "." + name).lstrip(".")
            allowed = (key.startswith(("self_attn.", "mlp.")) if role == "text_encoder"
                       else key.startswith(("attn.", "ff.")))
            if type(child) is nn.Linear and allowed:
                parent._modules[name] = Int8Linear(child)
                count += 1
            else:
                visit(child, key)
    for layer in target:
        visit(layer, "")
    if not count:
        raise ValueError(f"{role} 找不到经过验证的 INT8 线性层")
    return count


def quantized_components(pipe, workflow, precision, repo, dtype, token=None, backend="torchao"):
    """Use upstream per-component loaders, targeting the selected workflow partition."""
    if precision == "bf16":
        return
    if backend == "pytorch_int8":
        import torch
        names = []
        if precision in ("int8_encoder", "int8_both"):
            names.append("text_encoder")
        if precision in ("int8_denoiser", "int8_both"):
            names.append("transformer_ref" if workflow == "ref2va" else "transformer")
        for name in names:
            pipe.load_components(names=[name], dtype=dtype)
            mod = getattr(pipe, name).requires_grad_(False)
            if name == "text_encoder":
                trim_conditioner(pipe)
            quantize_linear_weights(mod, name, torch)
        return
    from torchao.quantization import Int8WeightOnlyConfig
    if precision in ("int8_encoder", "int8_both"):
        from transformers import Qwen3VLForConditionalGeneration, TorchAoConfig
        config = TorchAoConfig(Int8WeightOnlyConfig(version=2), modules_to_not_convert=[
            "model.visual", "model.language_model.embed_tokens", "model.language_model.norm", "lm_head"])
        encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            repo, subfolder="text_encoder", dtype=dtype, quantization_config=config, token=token)
        pipe.update_components(text_encoder=encoder.requires_grad_(False))
    if precision in ("int8_denoiser", "int8_both"):
        from diffusers import MiniMaxH3Transformer3DModel, TorchAoConfig
        name = "transformer_ref" if workflow == "ref2va" else "transformer"
        config = TorchAoConfig(Int8WeightOnlyConfig(version=2), modules_to_not_convert=[
            "proj_in", "audio_proj_in", "context_embedder", "time_embedder", "time_proj",
            "token_refiner", "norm_out", "proj_out", "audio_proj_out"])
        model = MiniMaxH3Transformer3DModel.from_pretrained(
            repo, subfolder=name, dtype=dtype, quantization_config=config, low_cpu_mem_usage=False, token=token)
        pipe.update_components(**{name: model.requires_grad_(False)})


def extra_blocks(free, reserved, peak_reserved, block, reserve, limit):
    """Budget in bytes. Never count inactive allocator pages as spare device memory."""
    if block <= 0 or limit <= 0:
        return 0
    # The most recent forward may already have released its working set.
    room = free - max(0, peak_reserved - reserved) - reserve
    return max(0, min(limit, int(room // (block * 1.1))))


def copy_overlap(epoch, transfers, kernels):
    """Intervals on each stream are ordered and disjoint. Intersect them in linear time."""
    def intervals(pairs):
        return [(epoch.elapsed_time(a), epoch.elapsed_time(b)) for a, b in pairs]

    copies, compute = intervals(transfers), intervals(kernels)
    total = sum(b - a for a, b in copies)
    overlap = 0.
    i = j = 0
    while i < len(copies) and j < len(compute):
        a, b = copies[i]
        c, d = compute[j]
        overlap += max(0., min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return dict(copy_ms=round(total, 3), overlapped_ms=round(overlap, 3),
                overlap=min(1., overlap / total) if total > 0 else 0.)


class BlockSwap:
    """One-block lookahead with exactly two reusable pinned/VRAM slots for dense immutable blocks."""
    def __init__(self, model, keep, torch, *, reserve_gib=None, max_extra=8, peak_gib=None):
        self.model, self.keep, self.torch = model, keep, torch
        self.blocks = list(model.transformer_blocks)
        self.stream = torch.cuda.Stream()
        self.handles = []
        self.slots = []
        self.shadows = {}
        self.tensors = []
        self.resident = []
        self.active = False
        self.last_transfer = 0
        self.timing = None
        self.reserve_gib = reserve_gib
        self.peak_gib = peak_gib
        self.max_extra = max_extra

    def enter(self, *, on_progress=None):
        torch = self.torch
        all_tensors = list(dict.fromkeys((*self.model.parameters(), *self.model.buffers())))
        self.shadows = {t: t.detach() for t in all_tensors}
        self.tensors = [list(dict.fromkeys((*b.parameters(), *b.buffers()))) for b in self.blocks[self.keep:]]
        if not self.tensors:
            raise ValueError("partial 需要至少一个交换块")
        first = self.tensors[0]
        layout = [(t.shape, t.dtype, t.stride()) for t in first]
        if any([(t.shape, t.dtype, t.stride()) for t in group] != layout for group in self.tensors):
            raise ValueError("交换块形状不一致")
        swapped = {id(t) for group in self.tensors for t in group}
        if sum(map(len, self.tensors)) != len(swapped):
            raise ValueError("交换块之间共享参数")
        self.resident = [t for t in all_tensors if id(t) not in swapped]
        self.active = True
        self.passes = 0
        self.promoted = self.high_keep = self.saved_bytes = 0
        self.growth = []
        self.shape = None
        self.first_overlap = None
        self.pressure = False
        self.block_bytes = sum(t.numel() * t.element_size() for t in first)
        self.copy_events = []
        self.compute_events = []
        try:
            res_total = sum(t.numel() * t.element_size() for t in self.resident)
            copied = 0
            if on_progress and res_total > 0:
                on_progress(0, res_total)
            for t in self.resident:
                t.data = self.shadows[t].to("cuda")
                nbytes = t.numel() * t.element_size()
                self.last_transfer += nbytes
                copied += nbytes
                if on_progress and res_total > 0:
                    on_progress(copied, res_total)
            for _ in range(2):
                self.slots.append(dict(cpu=[torch.empty_like(t, device="cpu", pin_memory=True) for t in first],
                                       gpu=[torch.empty_like(t, device="cuda") for t in first],
                                       ready=None, consumed=None))
            for i, b in enumerate(self.blocks[self.keep:]):
                self.handles.append(b.register_forward_pre_hook(self._before(i)))
                self.handles.append(b.register_forward_hook(self._after(i)))
            for block in self.blocks:
                self.handles.append(block.register_forward_pre_hook(self._compute_begin))
                self.handles.append(block.register_forward_hook(self._compute_end))
            self.handles.append(self.model.register_forward_pre_hook(self._begin, with_kwargs=True))
            self.epoch = self._event(torch.cuda.current_stream())
            self.stream.wait_stream(torch.cuda.current_stream())
            # The top-level pre-hook is installed during entry for an already active forward.
            self._prefetch(0)
            self.next_ready = True
        except BaseException:
            self.leave()
            raise

    def _adjust(self, args, kwargs):
        # The first invocation may already be in progress when enter() installs its hooks.
        shape = tuple((x.shape, x.dtype) for x in (*args, *kwargs.values()) if self.torch.is_tensor(x))
        changed = self.shape is not None and shape != self.shape
        self.shape = shape
        if self.passes < 2:
            return
        cuda = self.torch.cuda
        reserve = int(self.reserve_gib * 1024 ** 3)
        free, _ = cuda.mem_get_info()
        peak_room = None if self.peak_gib is None else int(self.peak_gib * 1024 ** 3) - cuda.max_memory_allocated()
        if changed or free < reserve or (self.promoted and peak_room is not None and peak_room < 0):
            # A prefix of previously streamed blocks has GPU storage of its own.
            # Drop it before starting another pass, retaining the two original swap slots.
            self.pressure = True
            for group in self.tensors[:self.promoted]:
                for t in group:
                    t.data = self.shadows[t]
            self.promoted = 0
            return
        if self.passes != 2:
            return
        # A promotion may use overestimated activations, never increase the admitted peak.
        if peak_room is not None:
            free = min(free, reserve + peak_room)
        count = extra_blocks(free, cuda.memory_reserved(), cuda.max_memory_reserved(), self.block_bytes,
                             reserve, min(len(self.tensors) - 2, self.max_extra))
        if not count:
            return
        # No forced device sync. At the third pass, the first pass should be complete.
        # If transfers are already hidden by compute, keep the original headroom.
        copies = self.copy_events[:len(self.tensors)]
        kernels = self.compute_events[:len(self.blocks)]
        if (len(copies) != len(self.tensors) or len(kernels) != len(self.blocks)
                or not copies[-1][1].query() or not kernels[-1][1].query()):
            return
        self.first_overlap = copy_overlap(self.epoch, copies, kernels)["overlap"]
        if self.first_overlap >= .95:
            return
        try:
            for _ in range(count):
                self.growth.append([self.torch.empty_like(t, device="cuda") for t in self.tensors[0]])
                if cuda.mem_get_info()[0] < reserve:
                    self.growth.clear()
                    self.pressure = True
                    break
        except self.torch.OutOfMemoryError:
            # Optional cache growth must not make an otherwise valid static plan fail.
            self.growth.clear()
            self.pressure = True

    def _begin(self, module, args, kwargs):
        if not self.next_ready:
            if self.reserve_gib is not None and not self.pressure and (self.passes <= 2 or self.promoted):
                self._adjust(args, kwargs)
            self.saved_bytes += self.promoted * self.block_bytes
            self._prefetch(self.promoted)
            self.next_ready = True

    def _event(self, stream):
        ev = self.torch.cuda.Event(enable_timing=True)
        stream.record_event(ev)
        return ev

    def _compute_begin(self, module, args):
        self.current_start = self._event(self.torch.cuda.current_stream()) if self.passes < 2 else None

    def _compute_end(self, module, args, output):
        if self.current_start is not None:
            self.compute_events.append((self.current_start, self._event(self.torch.cuda.current_stream())))
        if module is self.blocks[-1]:
            self.passes += 1

    def _prefetch(self, index):
        slot = self.slots[index % 2]
        if slot["ready"] is not None:
            slot["ready"].synchronize()  # the CPU may now write this pinned slot
        for tensor, cpu in zip(self.tensors[index], slot["cpu"]):
            cpu.copy_(self.shadows[tensor])
        with self.torch.cuda.stream(self.stream):
            if slot["consumed"] is not None:
                self.stream.wait_event(slot["consumed"])  # device slot may be overwritten after compute
            first = self._event(self.stream) if self.passes < 2 else None
            for cpu, gpu in zip(slot["cpu"], slot["gpu"]):
                gpu.copy_(cpu, non_blocking=True)
                self.last_transfer += cpu.numel() * cpu.element_size()
            if first is not None:
                self.copy_events.append((first, self._event(self.stream)))
            slot["ready"] = self.stream.record_event()

    def _before(self, i):
        def before(module, args):
            if i < self.promoted:
                return
            slot = self.slots[i % 2]
            self.torch.cuda.current_stream().wait_event(slot["ready"])
            for t, gpu in zip(self.tensors[i], slot["gpu"]):
                t.data = gpu
            if i + 1 < len(self.tensors):
                self._prefetch(i + 1)
        return before

    def _after(self, i):
        def after(module, args, output):
            if i < self.promoted:
                return
            slot = self.slots[i % 2]
            slot["consumed"] = self.torch.cuda.current_stream().record_event()
            if self.growth:
                # Keep the just-consumed weights in place. No extra H2D copy.
                slot["gpu"] = self.growth.pop()
                self.promoted += 1
                self.high_keep = self.promoted
            else:
                for t in self.tensors[i]:
                    t.data = self.shadows[t]
            if i + 1 == len(self.tensors):
                self.next_ready = False
        return after

    def leave(self):
        if not self.active:
            return
        self.torch.cuda.synchronize()
        if self.copy_events and self.compute_events:
            self.timing = dict(copy_overlap(self.epoch, self.copy_events, self.compute_events),
                               first_overlap=self.first_overlap,
                               peak_keep=self.keep + self.high_keep, extra_released=self.pressure and self.high_keep > 0,
                               growth_blocked=self.pressure and not self.high_keep,
                               saved_h2d_bytes=self.saved_bytes)
        for h in self.handles:
            h.remove()
        for t, cpu in self.shadows.items():
            t.data = cpu
        self.handles.clear()
        self.slots.clear()
        self.growth.clear()
        self.shadows.clear()
        self.active = False


def verify_block_swap(torch):
    from torch import nn
    class Stack(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = nn.ModuleList([nn.Linear(32, 32) for _ in range(5)])

        def forward(self, x):
            for block in self.transformer_blocks:
                x = block(x)
            return x

    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        model = Stack().eval().to(dtype=torch.bfloat16, device="cuda")
        x = torch.arange(256, device="cuda", dtype=torch.bfloat16).reshape(8, 32)
        reference = model(x)
        model.to("cpu")
        swap = BlockSwap(model, 2, torch)
        swap.enter()
        try:
            return torch.equal(reference, model(x)) and torch.equal(reference, model(x))
        finally:
            swap.leave()


def bind_checkpoint_pages(module, folder):
    """Use clean, reclaimable pages of verified BF16 safetensors as immutable CPU shadows."""
    import torch
    index = next(folder.glob("*.safetensors.index.json"), None)
    if index is None:
        return False
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    try:
        names = json.loads(index.read_text())["weight_map"]
        shards = {}
        matched = total = 0
        for name, tensor in module.named_parameters():
            total += tensor.numel() * tensor.element_size()
            file = names.get(name, "")
            if not file or Path(file).name != file or tensor.device.type != "cpu" or not tensor.is_contiguous():
                continue
            if file not in shards:
                path = folder / file
                with path.open("rb") as stream:
                    length, = struct.unpack("<Q", stream.read(8))
                    if not 2 <= length <= 100_000_000:
                        return False
                    descriptors = json.loads(stream.read(length))
                backing = torch.from_file(str(path), shared=False, size=path.stat().st_size, dtype=torch.uint8)
                shards[file] = backing, descriptors, 8 + length
            backing, descriptors, header = shards[file]
            row = descriptors.get(name, {})
            if dtypes.get(row.get("dtype")) != tensor.dtype or tuple(row.get("shape", ())) != tuple(tensor.shape):
                continue
            start, end = row["data_offsets"]
            nbytes = tensor.numel() * tensor.element_size()
            if end - start != nbytes or start < 0 or header + end > backing.numel():
                return False
            mapped = backing.narrow(0, header + start, nbytes).view(tensor.dtype).reshape(tensor.shape)
            # Never silently substitute a converted, transposed, fine-tuned or merged tensor.
            if torch.equal(tensor.detach(), mapped):
                tensor.data = mapped
                matched += nbytes
        # Charge a bounded unmatched remainder to the existing host working reserve.
        return total > 0 and total - matched <= min(total * .015, 256 * 1024 ** 2)
    except (OSError, KeyError, ValueError, RuntimeError, struct.error):
        return False


DEFAULT_H3_REPO = DEFAULT_VIDEO_REPO


def disk_origin(module, role, repo=DEFAULT_H3_REPO):
    if not Path("/proc/self/maps").is_file():
        return False
    from huggingface_hub import try_to_load_from_cache
    target_repo = str(repo or "").strip() or DEFAULT_H3_REPO
    index = try_to_load_from_cache(target_repo, "modular_model_index.json")
    return isinstance(index, str) and bind_checkpoint_pages(module, Path(index).parent / role)


def install_group(module, role, placement, spool, repo=DEFAULT_H3_REPO):
    import torch
    from diffusers.hooks import apply_group_offloading
    target = module.model if role == "text_encoder" else module
    kwargs = dict(onload_device="cuda", offload_device="cpu", offload_type="block_level",
                  num_blocks_per_group=1, use_stream=True, low_cpu_mem_usage=True)
    if role == "text_encoder":
        kwargs["block_modules"] = ["language_model", "visual"]
    if placement == "disk":
        if disk_origin(module, role, repo=repo):
            target._h3_backing_kind = "checkpoint_mmap"
        else:
            kwargs["offload_to_disk_path"] = str(spool / role)
            target._h3_backing_kind = "group_files"
    if role != "text_encoder":
        apply_group_offloading(target.requires_grad_(False), **kwargs)
        return
    # Qwen3VLModel calls get_input_embeddings() before language_model.forward.
    # Keep the table out of the parent's native (possibly disk-backed) unmatched group.
    language = target.language_model
    embedding = language.embed_tokens
    original = embedding.forward
    language.embed_tokens = torch.nn.Identity()
    try:
        apply_group_offloading(target.requires_grad_(False), **kwargs)
    finally:
        language.embed_tokens = embedding
    embedding.requires_grad_(False)
    had_instance = "forward" in vars(embedding)

    @wraps(original)
    def lookup(ids, *args, **kwargs):
        return original(ids.to(embedding.weight.device), *args, **kwargs).to(ids.device)
    embedding.forward = lookup

    def restore():
        if had_instance:
            embedding.forward = original
        else:
            del embedding.forward
    target._h3_restore_embedding = restore


def remove_group(module, discard):
    from diffusers.hooks import HookRegistry
    from diffusers.hooks.group_offloading import _GROUP_OFFLOADING, _LAZY_PREFETCH_GROUP_OFFLOADING, _LAYER_EXECUTION_TRACKER
    if not discard:
        restored = set()
        for child in module.modules():
            reg = getattr(child, "_diffusers_hook", None)
            hook = reg.get_hook(_GROUP_OFFLOADING) if reg else None
            if hook is not None and id(hook.group) not in restored:
                restored.add(id(hook.group))
                hook.group.offload_()
    registry = HookRegistry.check_if_exists_or_initialize(module)
    for name in (_GROUP_OFFLOADING, _LAZY_PREFETCH_GROUP_OFFLOADING, _LAYER_EXECUTION_TRACKER):
        registry.remove_hook(name, recurse=True)
    restore = getattr(module, "_h3_restore_embedding", None)
    if restore:
        restore()
        del module._h3_restore_embedding


class Layout:
    """Own full, native-group and partial placement, including H3's manual encoder pre_forward."""
    def __init__(self, pipe, den_name, plan, spool=None, installed=(), repo=DEFAULT_H3_REPO):
        import torch
        from accelerate.hooks import ModelHook, add_hook_to_module
        from accelerate.utils import send_to_device
        self.torch = torch
        self.spool = Path(spool or tempfile.mkdtemp(prefix="h3-groups-"))
        self.repo = str(repo or "").strip() or DEFAULT_H3_REPO
        self.modules = {k: v for k, v in pipe.components.items() if isinstance(v, torch.nn.Module)}
        pl = plan["placement"]
        self.modes = {k: "full" for k in self.modules}
        self.modes.update(text_encoder=pl["encoder"], **{den_name: pl["denoiser"]})
        if pl["denoiser"] == "resident":
            self.modes = dict.fromkeys(self.modules, "resident")
        self.den_name = den_name
        self.swap = BlockSwap(self.modules[den_name], pl["keep"], torch) if pl["denoiser"] == "partial" else None
        self.active = None
        self.full_shadow = {}
        self.hooked = []
        self.grouped = set(installed)
        self.h2d = self.d2h = 0
        self.model_bytes = {k: parameter_bytes(module) for k, module in self.modules.items()}
        owner = self

        class Stage(ModelHook):
            execution_device = torch.device("cuda:0")

            def pre_forward(self, module, *args, **kwargs):
                owner.activate(self.name)
                return send_to_device(args, self.execution_device), send_to_device(kwargs, self.execution_device)

        try:
            for name, mod in self.modules.items():
                mode = self.modes[name]
                if mode in ("cpu", "disk") and name not in self.grouped:
                    self.grouped.add(name)
                    install_group(mod, name, mode, self.spool, repo=self.repo)
                if mode == "resident":
                    mod.to("cuda")
                    self.h2d += self.model_bytes[name]
                hook = Stage()
                hook.name = name
                add_hook_to_module(mod, hook)
                self.hooked.append(name)
        except BaseException:
            self.close(discard=True)
            raise

    def activate(self, name, *, on_progress=None):
        if name == self.active:
            return
        self.release()
        self.active = name
        mode = self.modes[name]
        if mode == "full":
            module = self.modules[name]
            self.h2d += self.model_bytes[name]
            params = list(module.parameters())
            if all(type(t) in (self.torch.nn.Parameter, self.torch.Tensor) for t in params):
                total_bytes = sum(t.numel() * t.element_size() for t in params)
                copied = 0
                if on_progress and total_bytes > 0:
                    on_progress(0, total_bytes)
                self.full_shadow = {t: t.detach() for t in params}
                for t, cpu in self.full_shadow.items():
                    t.data = cpu.to("cuda")
                    copied += t.numel() * t.element_size()
                    if on_progress and total_bytes > 0:
                        on_progress(copied, total_bytes)
                self._buffers_to(module, "cuda")
            else:
                total_bytes = self.model_bytes[name]
                if on_progress and total_bytes > 0:
                    on_progress(0, total_bytes)
                module.to("cuda")
                if on_progress and total_bytes > 0:
                    on_progress(total_bytes, total_bytes)
        elif mode == "partial":
            self.swap.enter(on_progress=on_progress)

    @staticmethod
    def _buffers_to(module, device):
        moved = {}
        for child in module.modules():
            for key, buf in child._buffers.items():
                if buf is not None:
                    if id(buf) not in moved:
                        moved[id(buf)] = buf.to(device)
                    child._buffers[key] = moved[id(buf)]

    def release(self):
        if self.active is None:
            return
        mode = self.modes[self.active]
        if mode == "full":
            module = self.modules[self.active]
            if self.full_shadow:
                self.torch.cuda.current_stream().synchronize()
                for t, cpu in self.full_shadow.items():
                    t.data = cpu
                self.full_shadow.clear()
                self.d2h += sum(b.numel() * b.element_size() for b in module.buffers() if b.is_cuda)
                self._buffers_to(module, "cpu")
            else:
                module.to("cpu")
                self.d2h += self.model_bytes[self.active]
        elif mode == "partial":
            self.swap.leave()
        self.active = None

    def close(self, discard=False):
        from accelerate.hooks import remove_hook_from_module
        if discard and self.active is not None and self.modes[self.active] == "full":
            self.active = None
            self.full_shadow.clear()
        else:
            self.release()
        for name in self.hooked:
            remove_hook_from_module(self.modules[name])
        for name in self.grouped:
            target = self.modules[name].model if name == "text_encoder" else self.modules[name]
            if self.modes[name] == "disk" and getattr(target, "_h3_backing_kind", None) != "checkpoint_mmap" and not discard:
                raise RuntimeError("磁盘权重重配置须重载原 checkpoint")
            remove_group(target, discard)
        for name, mode in self.modes.items():
            if mode == "resident" and not discard:
                self.modules[name].to("cpu")
        shutil.rmtree(self.spool, ignore_errors=True)
        self.hooked.clear()
        self.grouped.clear()
