"""Native ComfyUI workload binding for single-sampler API graphs.

Resolve preparation nodes once. Always execute the original sampler, VAE and
PNG writer; only the final model input differs. No server/output cache.
"""

from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import inspect
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import CodeType

import torch
from safetensors.torch import load_file, save_file

from .ops import KEY, accelerate
from .verify import direct_enabled, need, sha


def fingerprint(value):
    digest = hashlib.sha256()

    def visit(v):
        if isinstance(v, torch.Tensor):
            x = v.detach().contiguous().cpu()
            digest.update(str((x.dtype, tuple(x.shape))).encode())
            digest.update(x.reshape(-1).view(torch.uint8).numpy())
        elif isinstance(v, (tuple, list, dict)):
            digest.update(type(v).__name__.encode() + b"[")
            for item in sorted(v.items()) if isinstance(v, dict) else v:
                visit(item)
            digest.update(b"]")
        else:
            digest.update(json.dumps(v, allow_nan=False, sort_keys=True).encode() + b";")

    visit(value)
    return digest.hexdigest()


_EXTRAS = {
    "ModelSamplingAuraFlow": "nodes_model_advanced",
    "EmptyFlux2LatentImage": "nodes_flux",
    "SkipLayerGuidanceDiTSimple": "nodes_slg",
    "LoraLoaderBypassModelOnly": "nodes_lora_debug",
    "MiniMaxH3ImageConditioning": "nodes_minimax_h3",
    "SamplerCustomAdvanced": "nodes_custom_sampler",
    "ManualSigmas": "nodes_custom_sampler",
    "BasicGuider": "nodes_custom_sampler",
    "CFGGuider": "nodes_custom_sampler",
    "RandomNoise": "nodes_custom_sampler",
    "KSamplerSelect": "nodes_custom_sampler",
    "StringConcatenate": "nodes_string",
}


# (out_features, in_features) of the quantized linear layers in each block
H3_DIMS = {
    "attn.qkv_proj": (21504, 5376),
    "attn.out_proj": (5376, 7168),
    "mlp.fc1": (28672, 5376),
    "mlp.fc2": (5376, 14336),
}
MOSS_DIMS = {
    "proj.qkv": (9216, 3072),
    "proj.o": (3072, 3072),
    "proj.ffn_up_gate": (16384, 3072),
    "proj.ffn_down": (3072, 8192),
}


def native_sources(features):
    """Resolve the actual imported reference; a version string cannot distinguish the slice patch."""
    modules = [
        "nodes",
        "comfy.sd",
        "comfy.ops",
        "comfy.model_patcher",
        "comfy.samplers",
        "comfy.sample",
        "comfy.ldm.minimax.model",
        "comfy.ldm.moss_image.model",
        "comfy.ldm.modules.attention",
        "comfy.weight_adapter.bypass",
        "comfy.weight_adapter.lora",
        "comfy_extras.nodes_slg",
        "comfy_extras.nodes_custom_sampler",
        "comfy_extras.nodes_lora_debug",
    ]
    if "moodboard" in features:
        modules += [
            "moss_moodboard.nodes",
            "moss_moodboard.moss_backend",
            "moss_moodboard.ref_control_core.grouped_ref_attn",
        ]
    return {Path(importlib.import_module(m).__file__).resolve() for m in modules}


def _code(fn, name):
    return next(c for c in fn.__code__.co_consts if isinstance(c, CodeType) and c.co_name == name)


@contextmanager
def callbacks(features, pdd=None):
    """PEP 669 local events: observe the actual owner callback, never replace attention/SLG."""
    counts = {k: Counter() for k in features}
    codes = {}
    if pdd is not None:
        from comfy.ldm.minimax.model import _pdd_head

        codes[_pdd_head.__code__] = "pdd"
    if "slg22" in features:
        from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple

        codes[_code(SkipLayerGuidanceDiTSimple.execute, "skip")] = "slg22"
    if "moodboard" in features:
        from moss_moodboard.ref_control_core.grouped_ref_attn import _mix

        codes[_mix.__code__] = "moodboard"
    with ExitStack() as stack:
        if codes:
            mon = sys.monitoring  # Python >=3.12; no slow whole-process profiler in an A/B
            tid = next(i for i in range(6) if mon.get_tool(i) is None)
            mon.use_tool_id(tid, "blackwell-phase1")
            stack.callback(mon.free_tool_id, tid)

            def called(code, _offset):
                frame = sys._getframe(1)
                if codes[code] == "pdd":
                    pdd.append([frame.f_locals["start"], frame.f_locals["stop"]])
                elif codes[code] == "slg22":
                    opts = frame.f_locals["args"]["transformer_options"]
                    if opts.get("block_index") == 22 and opts.get("cond_or_uncond") == [1]:
                        counts["slg22"]["uncond:block22"] += 1
                else:
                    loc = frame.f_locals
                    parent = frame.f_back.f_locals
                    if loc["weighted"] and loc["g"] != 0 and frame.f_back.f_code.co_name == "override":
                        counts["moodboard"][f"mix:block{parent['block_key'][1]}"] += 1

            mon.register_callback(tid, mon.events.PY_START, called)
            stack.callback(mon.register_callback, tid, mon.events.PY_START, None)
            for code in codes:
                mon.set_local_events(tid, code, mon.events.PY_START)
                stack.callback(mon.set_local_events, tid, code, 0)
        yield counts


class NativeGraph:
    def __init__(self, f, arms=("ctl", "cand"), *, collecting=False, production=True):
        import nodes
        import folder_paths
        import comfyui_version

        need(comfyui_version.__version__ == "0.46.0", "requires ComfyUI v0.46.0")
        self.f = f
        self.collecting = collecting
        self.assets = {Path(p).resolve() for p in f["assets"]}
        for category, paths in f.get("model_dirs", {}).items():
            for directory in paths:
                folder_paths.add_model_folder_path(category, directory, is_default=True)
        need(Path(f["workflow"]).resolve() in self.assets, "unfrozen workflow")
        graph = json.loads(Path(f["workflow"]).read_text())
        self.graph = graph.get("prompt", graph)
        self.classes = dict(nodes.NODE_CLASS_MAPPINGS)
        self.cache = {}
        for cls, module in _EXTRAS.items():
            self.classes[cls] = getattr(importlib.import_module("comfy_extras." + module), cls)
        for path in f.get("node_files", []):
            p = Path(path).resolve()
            need(p in self.assets, "unfrozen custom node")
            spec = importlib.util.spec_from_file_location("bw_fixture_" + sha(p)[:12], p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            need(
                set(mod.NODE_CLASS_MAPPINGS) == {"MossConvRotCheckedBypass"},
                "the external strict node MUST NOT replace a stock class",
            )
            self.classes.update(mod.NODE_CLASS_MAPPINGS)
        if "moodboard" in f["features"]:
            from moss_moodboard.nodes import MoodboardSelector, MOSSMoodboardApply

            self.classes.update(MoodboardSelector=MoodboardSelector, MOSSMoodboardApply=MOSSMoodboardApply)
        samplers = [
            k for k, v in self.graph.items() if v["class_type"] in ("KSampler", "SamplerCustomAdvanced")
        ]
        need(len(samplers) == 1, "Phase 1 requires one complete native sampler")
        self.sid = samplers[0]
        self.sampler = self.graph[self.sid]
        decodes = [
            k
            for k, v in self.graph.items()
            if v["class_type"] == "VAEDecode" and v["inputs"]["samples"] == [self.sid, 0]
        ]
        need(
            len(decodes) == 1
            and any(
                v["class_type"] == "SaveImage" and v["inputs"]["images"] == [decodes[0], 0]
                for v in self.graph.values()
            ),
            "need native final latent -> VAEDecode -> SaveImage",
        )
        self.vae = self.resolve(self.graph[decodes[0]]["inputs"]["vae"])
        inputs = self.sampler["inputs"]
        if self.sampler["class_type"] == "KSampler":
            need(
                inputs["denoise"] == 1
                and inputs["cfg"] == ({"moss": 3.0, "h3": 1.0}[f["model"]])
                and inputs["steps"] == (50 if f["model"] == "moss" else 6),
                "wrong CFG/steps/denoise",
            )
            link = inputs["model"]
        else:
            guider = self.graph[inputs["guider"][0]]
            need(
                guider["class_type"] in ("CFGGuider", "BasicGuider")
                and self.graph[inputs["noise"][0]]["class_type"] == "RandomNoise",
                "unsupported guider/noise",
            )
            cfg = 1.0 if guider["class_type"] == "BasicGuider" else self.resolve(guider["inputs"]["cfg"])
            need(cfg == {"moss": 3.0, "h3": 1.0}[f["model"]], "wrong custom-sampler CFG")
            link = guider["inputs"]["model"]
        self.base = self.resolve(link)
        unet = self.base.model.diffusion_model
        from comfy.ldm.minimax.model import MiniMaxH3ImageModel
        from comfy.ldm.moss_image.model import MOSSImage

        is_moss = f["model"] == "moss"
        need(
            isinstance(unet, MOSSImage if is_moss else MiniMaxH3ImageModel)
            and len(unet.layers if is_moss else unet.blocks) == (42 if is_moss else 50),
            "wrong production model",
        )
        if production:
            for i, block in enumerate(unet.layers if is_moss else unet.blocks):
                for name, shape in (MOSS_DIMS if is_moss else H3_DIMS).items():
                    layer = block.get_submodule(name)
                    need(
                        (layer.out_features, layer.in_features) == shape,
                        f"not a production block: {i}.{name} should be {shape}",
                    )
            need(
                native_sources(f["features"]) <= self.assets,
                "actual reference code differs from frozen checkout",
            )
        if not is_moss:
            need(unet.final_layer.pdd_steps == 6, "expected six PDD heads")
        attention = f.get("attention", "workflow")
        if attention == "sdpa":
            from comfy.ldm.modules.attention import attention_pytorch

            need(
                "optimized_attention_override" not in self.base.model_options["transformer_options"]
                and "moodboard" not in f["features"],
                "refusing to replace an existing attention owner",
            )
            self.base = self.base.clone()
            self.base.set_model_optimized_attention(attention_pytorch)
        else:
            need(attention == "workflow", "unknown attention selection")
        options = {k: v for k, v in f["candidate"].items() if k != "direct_load"}
        self.models = {}
        for arm in arms:
            model = self.base.clone() if arm == "ctl" else accelerate(self.base, **options)
            if arm == "cand" and model is self.base and direct_enabled(f):
                model = self.base.clone()  # loader-only A/B still runs the complete stock sampler
            self.models[arm] = model
        need(self.models.get("cand") is not self.base, "candidate is disabled")
        self.trace = None
        from comfy.patcher_extension import WrappersMP

        def inputs_seen(
            executor, noise, latent, sampler, sigmas, denoise_mask, callback, disable_pbar, seed, **kwargs
        ):
            trace = self.trace
            need(trace is not None and "sigmas" not in trace, "unexpected sampler restart")
            trace["sigmas"] = sigmas.detach().cpu().tolist()
            trace["work"] = {
                "noise": fingerprint(noise),
                "initial_latent": fingerprint(latent),
                "conditioning": self.conditioning,
            }
            trace["step_ids"] = []

            def observed(step, x0, x, total):
                need(total == len(trace["sigmas"]) - 1, "unexpected sampler callback length")
                trace["step_ids"].append(step)
                if callback is not None:
                    return callback(step, x0, x, total)

            return executor(
                noise, latent, sampler, sigmas, denoise_mask, observed, disable_pbar, seed, **kwargs
            )

        for model in self.models.values():
            model.add_wrapper_with_key(WrappersMP.OUTER_SAMPLE, KEY + "_inputs", inputs_seen)

    def resolve(self, link):
        if not (
            isinstance(link, list) and len(link) == 2 and isinstance(link[0], str) and link[0] in self.graph
        ):
            return link
        nid, slot = link
        if nid not in self.cache:
            node = self.graph[nid]
            cls = node["class_type"]
            allowed = set(_EXTRAS) | {
                "UNETLoader",
                "CLIPLoader",
                "VAELoader",
                "CLIPTextEncode",
                "LoraLoaderModelOnly",
                "MossConvRotCheckedBypass",
                "MOSSMoodboardApply",
                "MoodboardSelector",
                "ConditioningZeroOut",
                "LoadImage",
            }
            need(cls in allowed and cls != "SamplerCustomAdvanced", f"unapproved preparation node: {cls}")
            kwargs = {k: self.resolve(v) for k, v in node["inputs"].items()}
            import folder_paths

            for k, category in (
                ("clip_name", "text_encoders"),
                ("unet_name", "diffusion_models"),
                ("vae_name", "vae"),
                ("lora_name", "loras"),
            ):
                if k in kwargs:
                    actual = Path(folder_paths.get_full_path_or_raise(category, kwargs[k])).resolve()
                    need(actual in self.assets, f"actual {category} file not fingerprinted: {actual}")
            if cls == "LoadImage":
                need(
                    Path(folder_paths.get_annotated_filepath(kwargs["image"])).resolve() in self.assets,
                    "unfrozen image",
                )
            if cls == "MoodboardSelector":
                need(kwargs["board"] != "ACTIVE", "freeze a specific board")
            if cls in ("LoraLoaderBypassModelOnly", "MossConvRotCheckedBypass"):
                with torch.inference_mode(False), torch.no_grad():
                    result = self.invoke(cls, kwargs)
            else:
                result = self.invoke(cls, kwargs)
            if cls == "MoodboardSelector":
                board = fingerprint(result[0])
                if self.f.get("board_digest") is None and self.collecting:
                    self.f["board_digest"] = board
                need(board == self.f.get("board_digest"), "board changed or not frozen")
            self.cache[nid] = result
        return self.cache[nid][slot]

    def invoke(self, cls, kwargs):
        typ = self.classes[cls]
        if hasattr(typ, "execute"):
            return typ.execute(**kwargs)
        return getattr(typ(), typ.FUNCTION)(**kwargs)

    def sampler_args(self, model, seed):
        s = self.sampler
        if s["class_type"] == "KSampler":
            kw = {k: self.resolve(v) for k, v in s["inputs"].items() if k not in ("model", "seed")}
            self.conditioning = fingerprint((kw["positive"], kw["negative"]))
            return dict(kw, model=model, seed=seed)
        inputs = s["inputs"]
        gu = self.graph[inputs["guider"][0]]
        kw = {k: self.resolve(v) for k, v in gu["inputs"].items() if k != "model"}
        self.conditioning = fingerprint(kw)
        args = {k: self.resolve(v) for k, v in inputs.items() if k not in ("guider", "noise")}
        return dict(
            args,
            guider=self.invoke(gu["class_type"], dict(kw, model=model))[0],
            noise=self.invoke("RandomNoise", dict(noise_seed=seed))[0],
        )

    @torch.inference_mode()
    def run(self, arm, seed, directory, *, capture=False):
        import nodes
        from comfy.weight_adapter.bypass import BypassForwardHook

        need(directory.is_dir() and not any(directory.iterdir()), "arm directory must be new and empty")
        model = self.models[arm]
        cuda = model.load_device.type == "cuda"
        net = model.model.diffusion_model
        image_start = time.perf_counter()
        args = self.sampler_args(model, seed)
        prepare_s = time.perf_counter() - image_start
        pairs = []
        trace = {}
        self.trace = trace
        dispatch = model.get_attachment(KEY)
        if dispatch:
            dispatch.counts.clear()
        with ExitStack() as stack:
            pdd = [] if self.f["model"] == "h3" else None
            counts = stack.enter_context(callbacks(self.f["features"], pdd))
            blocks = net.layers if self.f["model"] == "moss" else net.blocks
            executed = [Counter() for _ in blocks]
            saved = set()
            descriptors = {}
            contexts = {}
            adapters = {}

            def seal(label, data):
                path = (directory / (label + ".safetensors")).resolve()
                save_file(
                    {k: v.detach().to("cpu", copy=True).contiguous() for k, v in data.items()}, str(path)
                )
                return str(path)

            def block_seen(i, counter):
                def observe_block(module, args, kwargs):
                    opts = kwargs.get("transformer_options")
                    if opts is None:
                        opts = args[3 if self.f["model"] == "moss" else 4]
                    branch = ",".join(map(str, opts.get("cond_or_uncond", [])))
                    counter[branch] += 1
                    if branch == "0":
                        step = len(trace["step_ids"])
                        phase = "first" if step == 0 else "last" if step == len(trace["sigmas"]) - 2 else None
                        label = f"block_{i}_{phase}"
                        if phase and label not in contexts:
                            attention = kwargs.get("attention") if self.f["model"] == "h3" else None
                            if self.f["model"] == "h3" and len(args) > 5:
                                attention = args[5]
                            # Comfy mutates block_index. Freeze this invocation's options,
                            # not a replacement attention function. A Moodboard owner can
                            # be active on only some steps/blocks.
                            contexts[label] = dict(opts), attention
                        if capture and phase and label not in descriptors:
                            bound = inspect.signature(module.forward).bind(*args, **kwargs)
                            p = bound.arguments
                            data = {"x": p["x"]}
                            kind = self.f["model"]
                            item = dict(
                                kind=kind,
                                phase=phase,
                                module=f"diffusion_model.{'layers' if kind == 'moss' else 'blocks'}.{i}",
                                has_override=callable(opts.get("optimized_attention_override")),
                                has_attention=contexts[label][1] is not None,
                            )
                            if kind == "moss":
                                data.update(mod=torch.stack(p["mod"]), pe=p["pe"])
                                if p.get("ref") is not None:
                                    item["ref_start"] = p["ref"][0]
                                    data["ref_mod"] = torch.stack(p["ref"][1])
                                data.update({k: p[k] for k in ("ref_kv", "mask") if p.get(k) is not None})
                            else:
                                data["t_emb"] = p["t_emb"]
                                if p.get("rope_freqs") is not None:
                                    data["rope_freqs"] = p["rope_freqs"]
                                item["segments"] = []
                                for j, (a, b, row) in enumerate(p["mod_segments"]):
                                    if isinstance(row, torch.Tensor):
                                        data[f"row_{j}"] = row
                                        row = f"row_{j}"
                                    item["segments"].append([a, b, row])
                            descriptors[label] = dict(item, file=seal(label, data))

                return observe_block

            for i, (m, c) in enumerate(zip(blocks, executed, strict=True)):
                stack.enter_context(m.register_forward_pre_hook(block_seen(i, c), with_kwargs=True))

            def enter(_module, _args):
                ev = torch.cuda.Event(enable_timing=True) if cuda else None
                if cuda:
                    ev.record()
                pairs.append([ev])

            def leave(_module, _args, _out):
                ev = torch.cuda.Event(enable_timing=True) if cuda else None
                if cuda:
                    ev.record()
                pairs[-1].append(ev)

            stack.enter_context(net.register_forward_pre_hook(enter))
            stack.enter_context(net.register_forward_hook(leave))

            def observe(name, m):
                def count(_module, _args):
                    fn = m.forward
                    h = getattr(fn, "bypass_hook", getattr(fn, "__self__", None))
                    entries = []
                    while isinstance(h, BypassForwardHook):
                        entries[0:0] = getattr(h, "slices", ()) or [(None, h.adapter)]
                        h = getattr(h.original_forward, "__self__", None)
                    for j, (off, ad) in enumerate(entries):
                        if ad.multiplier and not getattr(ad, "slice_zero", False):
                            key = f"{name}@{j}:{off[1] if off else 0}"
                            counts["lora"][key] += 1
                            if key not in adapters:
                                up, down, alpha = ad.weights[:3]
                                dtype = getattr(ad, "slice_dtype", None) or _args[0].dtype
                                if (
                                    off
                                    and getattr(ad, "slice_dtype", None) is None
                                    and dtype != torch.bfloat16
                                ):
                                    dtype = torch.float32
                                adapters[key] = dict(
                                    dtype=str(dtype),
                                    rank=down.size(0),
                                    width=up.size(0),
                                    scale=float(
                                        (alpha / down.size(0) if alpha is not None else 1) * ad.multiplier
                                    ),
                                )
                    if capture and entries and name not in saved:
                        saved.add(name)
                        # Point-wise linear bypass has zero cross-token interaction; bound probe length
                        # so blocks.safetensors fits cleanly in host RAM/disk while block_* stays full-length.
                        probe_x = _args[0]
                        if probe_x.ndim >= 2 and probe_x.size(-2) > 32:
                            probe_x = probe_x.narrow(-2, 0, 32).contiguous()
                        file = seal("linear_" + name, {"x": probe_x})
                        for off, ad in entries:
                            start, width = off[1:] if off else (0, m.out_features)
                            label = f"{name}_{start}_{width}"
                            descriptors[label] = dict(
                                kind="linear",
                                response=True,
                                file=file,
                                module="diffusion_model." + name,
                                slice=[start, width],
                            )

                return count

            if "lora" in counts:
                for name, m in net.named_modules():
                    if hasattr(m, "in_features") and hasattr(m, "out_features"):
                        stack.enter_context(m.register_forward_pre_hook(observe(name, m)))
            if cuda:
                torch.cuda.synchronize(model.load_device)
            start = time.perf_counter()
            latent = self.invoke(self.sampler["class_type"], args)[0]
            if cuda:
                torch.cuda.synchronize(model.load_device)
            wall = time.perf_counter() - start
        events = [a.elapsed_time(b) for a, b in pairs] if cuda else None
        trace.update(
            gpu_ms=sum(events) if cuda else None,
            dit_events_ms=events,
            wall_s=wall,
            nfe=len(pairs),
            pid=os.getpid(),
            pdd_spans=pdd,
            condition_prep_s=prepare_s,
            block_calls=list(map(dict, executed)),
        )
        # Actual callback count, not the advertised number of sigmas (see step observer below).
        trace["steps"] = len(trace["step_ids"])
        self.trace = None
        start = time.perf_counter()
        pixels = nodes.VAEDecode().decode(self.vae, latent)[0]
        if cuda:
            torch.cuda.synchronize(model.load_device)
        trace["vae_s"] = time.perf_counter() - start
        start = time.perf_counter()
        writer = nodes.SaveImage()
        writer.output_dir = str(directory)
        result = writer.save_images(pixels, filename_prefix="image")
        files = result["ui"]["images"]
        need(len(files) == 1, "batch must be one")
        (directory / files[0]["filename"]).rename(directory / "image.png")
        trace["png_complete_ns"] = time.perf_counter_ns()
        trace["png_s"] = time.perf_counter() - start
        trace["render_wall_s"] = time.perf_counter() - image_start
        dispatch_rows = dispatch.rows() if dispatch else []
        save_file(
            {"latent": latent["samples"].detach().cpu().contiguous()}, str(directory / "latent.safetensors")
        )
        if capture:
            self.f["probes"] = descriptors
        else:
            self.probes(model, directory, contexts)
        return trace, dict(
            features={k: dict(v) for k, v in counts.items()}, adapters=adapters, dispatch=dispatch_rows
        )

    def probes(self, model, directory, contexts):
        """Replay sealed real inputs; never compare different block trajectories for L1."""
        import comfy.model_management as mm

        mm.load_models_gpu([model])
        outputs = {}
        for label, desc in self.f["probes"].items():
            path = Path(desc["file"]).resolve()
            need(path in self.assets, "unfrozen probe inputs")
            v = {k: t.to(model.load_device) for k, t in load_file(str(path)).items()}
            block = model.model.get_submodule(desc["module"])
            x = v["x"]
            if desc["kind"] in ("moss", "h3"):
                opts, attention = contexts[label]
                need(
                    callable(opts.get("optimized_attention_override")) == desc["has_override"]
                    and (attention is not None) == desc["has_attention"],
                    f"{label}: fixed-input attention owner changed",
                )
            if desc["kind"] == "moss":
                ref = (desc["ref_start"], tuple(v["ref_mod"])) if "ref_mod" in v else None
                y = block(
                    x, tuple(v["mod"]), v["pe"], opts, ref=ref, ref_kv=v.get("ref_kv"), mask=v.get("mask")
                )
            elif desc["kind"] == "h3":
                segments = [(a, b, v[r] if isinstance(r, str) else r) for a, b, r in desc["segments"]]
                y = block(x, v["t_emb"], segments, v.get("rope_freqs"), opts, attention=attention)
            elif desc["kind"] == "linear":
                y = block(x)
                if desc.get("response"):
                    from comfy.weight_adapter.bypass import BypassForwardHook

                    fn = block.forward
                    h = getattr(fn, "bypass_hook", getattr(fn, "__self__", None))
                    need(isinstance(h, BypassForwardHook), "nonzero LoRA probe requires a real active bypass")
                    b = h.original_forward
                    while isinstance(getattr(b, "__self__", None), BypassForwardHook):
                        b = b.__self__.original_forward
                    raw = b(x)
                    if "slice" in desc:
                        raw = raw.narrow(-1, *desc["slice"])
                    outputs["base:" + label] = raw.detach().cpu().contiguous().clone()
            else:
                raise ValueError("unknown probe kind")
            if "slice" in desc:
                y = y.narrow(-1, *desc["slice"])
            outputs[label] = y.detach().cpu().contiguous().clone()
        save_file(outputs, str(directory / "blocks.safetensors"))


def run_single_arm(f, arm, seed, directory, *, capture=False):
    """The loader must be active BEFORE graph construction (UNet/VAE) and through lazy TE loads."""

    def render():
        return NativeGraph(f, arms=[arm], collecting=capture).run(arm, seed, directory, capture=capture)

    if not direct_enabled(f):
        return render()
    from .direct_loader import MIN_BYTES, _comfy_scope

    receipts = []

    def finished(row):
        receipts.append(dict(row, completed_ns=time.perf_counter_ns()))

    with _comfy_scope(MIN_BYTES, finished, direct=arm == "cand"):
        timing, cov = render()
    cov["loads"] = [r for r in receipts if r["completed_ns"] <= timing["png_complete_ns"]]
    return timing, cov
