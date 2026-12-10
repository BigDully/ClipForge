"""Standalone worker that runs the text-to-video model (never imported by the server).

Started by ``videogen_jobs`` as ``python videogen_worker.py spec.json`` (or ``--probe``).
It runs in its own process so the multi-GB model, any CUDA error and any out-of-memory
crash stay isolated from the web server, and the GPU is released the moment it exits.

Protocol: every line on stdout that starts with ``CFGEN `` is a JSON event; anything
else (library chatter) is ignored. Events: ``loading``, ``step``, ``scene_done``,
``done``, ``error``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback


def emit(**fields) -> None:
    print("CFGEN " + json.dumps(fields), flush=True)


def _add_libs() -> None:
    libs = os.environ.get("CLIPFORGE_GEN_LIBS")
    if libs and os.path.isdir(libs):
        sys.path.insert(0, libs)
        # Windows: torch's DLLs sit next to the package; make sure they are found even when
        # the package lives in a --target folder of an embeddable Python.
        torch_lib = os.path.join(libs, "torch", "lib")
        if os.path.isdir(torch_lib) and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(torch_lib)
            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")


def probe() -> None:
    _add_libs()
    info = {"torch": None, "cuda": False, "gpu": None, "diffusers": None}
    import torch  # noqa: WPS433

    info["torch"] = torch.__version__
    info["cuda"] = bool(torch.cuda.is_available())
    if info["cuda"]:
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    import diffusers  # noqa: WPS433

    info["diffusers"] = diffusers.__version__
    try:
        import ltx_core  # noqa: F401, WPS433
        import ltx_pipelines.distilled  # noqa: F401, WPS433

        info["ltx"] = True
    except Exception as exc:  # noqa: BLE001 - reported to the installer
        info["ltx"] = False
        info["ltx_error"] = f"{type(exc).__name__}: {exc}"
    emit(**info)


class FrameWriter:
    """Pipes raw RGB frames into ffmpeg to produce a near-lossless intermediate mp4."""

    def __init__(self, ffmpeg: str, path: str, width: int, height: int, fps: int) -> None:
        self.proc = subprocess.Popen(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "fast",
             "-crf", "12", "-pix_fmt", "yuv420p", path],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def write_all(self, frames) -> None:
        for frame in frames:
            self.proc.stdin.write(frame.tobytes())
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode("utf-8", "replace")
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg could not write the scene: " + err[-400:])


def to_uint8_frames(output):
    """Pipeline output ((F,H,W,3) float array in [0,1], or a list of PIL images) -> uint8 array."""
    import numpy as np

    if isinstance(output, (list, tuple)):
        return np.stack([np.asarray(f.convert("RGB")) for f in output]).astype("uint8")
    arr = np.asarray(output)
    if arr.dtype != np.uint8:
        arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype("uint8")
    return arr


def generate_wan(spec: dict) -> None:
    _add_libs()
    import numpy as np
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available to PyTorch. Check the NVIDIA driver, then reinstall the generator.")

    repo = spec["repo"]
    width, height, fps = spec["width"], spec["height"], spec["fps"]
    steps, guidance = spec["steps"], spec["guidance"]
    out_dir = spec["out_dir"]
    os.makedirs(out_dir, exist_ok=True)

    emit(event="loading", message="Loading the model (the first time this downloads about 34 GB)...")
    vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(repo, vae=vae, torch_dtype=torch.bfloat16)
    # Image-to-video pipeline sharing the very same weights (used to continue a scene from the
    # last frame of the previous one, so a multi-scene video keeps the same look and subject).
    i2v = None
    if spec.get("continuity") and len(spec["scenes"]) > 1:
        try:
            i2v = WanImageToVideoPipeline.from_pipe(pipe)
        except Exception as exc:  # noqa: BLE001 - fall back to independent scenes
            emit(event="warning", message=f"Scene continuity unavailable ({exc}); scenes will be independent.")
    # Components are moved to the GPU only while they run, so the 11 GB text encoder and the
    # 10 GB video model never have to sit in VRAM together.
    pipe.enable_model_cpu_offload()
    try:
        pipe.vae.enable_tiling()
    except Exception:  # noqa: BLE001 - older diffusers
        pass

    previous_last = None
    for idx, scene in enumerate(spec["scenes"]):
        seed = int(scene["seed"])
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def on_step(_pipe, step_index, _t, kwargs, _idx=idx):
            emit(event="step", scene=_idx, step=step_index + 1, steps=steps)
            return kwargs

        kwargs = dict(
            prompt=scene["prompt"], negative_prompt=spec["negative_prompt"], height=height, width=width,
            num_frames=int(scene["frames"]), guidance_scale=guidance, num_inference_steps=steps,
            generator=generator, callback_on_step_end=on_step, output_type="np",
        )
        emit(event="scene_start", scene=idx)
        started = time.time()
        if i2v is not None and previous_last is not None:
            result = i2v(image=Image.fromarray(previous_last), **kwargs)
        else:
            result = pipe(**kwargs)
        frames = to_uint8_frames(result.frames[0])
        previous_last = frames[-1]
        path = os.path.join(out_dir, f"scene_{idx:02d}.mp4")
        FrameWriter(spec["ffmpeg"], path, width, height, fps).write_all(frames)
        emit(event="scene_done", scene=idx, file=path, seconds=round(time.time() - started, 1))
        del result, frames
        torch.cuda.empty_cache()

    emit(event="done")


def convert_shard_to_bf16(src: str, dest: str) -> None:
    """Rewrite one safetensors shard with floating point tensors in bfloat16 (atomically)."""
    import torch
    from safetensors.torch import load_file, save_file

    tensors = load_file(src, device="cpu")
    converted = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).contiguous() for k, v in tensors.items()}
    del tensors
    tmp = dest + ".part"
    save_file(converted, tmp, metadata={"format": "pt"})
    os.replace(tmp, dest)


def prepare_ltx_files(spec: dict):
    """Download (first time only) and locate the LTX files; returns (checkpoint, upsampler, gemma_root)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    cfg = spec["ltx"]
    emit(event="loading", message="Preparing the model files (the first time this downloads about 96 GB)...")
    checkpoint = hf_hub_download(*cfg["checkpoint"])
    upsampler = hf_hub_download(*cfg["upsampler"])
    gemma_snapshot = snapshot_download(cfg["gemma_repo"], allow_patterns=cfg["gemma_patterns"])
    # The pipeline wants one Hugging Face style folder: weights from text_encoder/, tokenizer files
    # from tokenizer/. Lightricks stores the Gemma weights in float32 (49 GB), which cannot be
    # loaded onto a 32 GB card, while the model computes in bfloat16 anyway: convert the shards
    # once to bf16 (24.5 GB). Small files are hard-linked (copied where links are unavailable).
    root = os.path.join(os.environ.get("HF_HOME", "."), "ltx-gemma-root-bf16")
    os.makedirs(root, exist_ok=True)
    for sub in ("text_encoder", "tokenizer"):
        src_dir = os.path.join(gemma_snapshot, sub)
        for name in sorted(os.listdir(src_dir)):
            dest = os.path.join(root, name)
            src = os.path.realpath(os.path.join(src_dir, name))
            if name.endswith(".safetensors"):
                if not os.path.exists(dest):
                    emit(event="loading", message=f"Converting the text encoder to bf16, one time only ({name})...")
                    convert_shard_to_bf16(src, dest)
            elif not os.path.exists(dest):
                try:
                    os.link(src, dest)
                except OSError:
                    import shutil

                    shutil.copyfile(src, dest)
    return checkpoint, upsampler, root


def patch_tqdm_progress() -> None:
    """Report the denoising steps (the only progress bars created without a title) as events."""
    import tqdm.std as std

    original = std.tqdm.update

    def update(self, n=1):
        result = original(self, n)
        try:
            if not self.desc and self.total and self.total <= 64:
                emit(event="tick", n=int(self.n), total=int(self.total))
        except Exception:  # noqa: BLE001 - progress must never break generation
            pass
        return result

    std.tqdm.update = update


def last_frame_png(ffmpeg: str, video: str, png: str) -> None:
    """Save the last frame of ``video`` (continuity: the next scene starts from it)."""
    proc = subprocess.run(
        [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-sseof", "-0.2", "-i", video,
         "-update", "1", "-q:v", "1", png],
        capture_output=True,
    )
    if proc.returncode != 0 or not os.path.exists(png):
        raise RuntimeError("Could not read the last frame of the previous scene: " + proc.stderr.decode("utf-8", "replace")[-300:])


class StreamingSafeOpen:
    """Drop-in for the parts of ``safetensors.safe_open`` that the LTX libraries use, reading one
    tensor at a time instead of mapping the whole file.

    The real ``safe_open(framework="pt")`` maps the entire file as *private* memory, which Windows
    charges in full to the system's virtual-memory (commit) budget: opening the 46 GB LTX checkpoint
    reserves 46 GB, and the worker reached 50-70 GB while holding only a few GB in RAM. Once RAM plus
    the page file runs out - for instance while Windows is still enlarging the page file - the next
    allocation fails with "Attempted to access the data pointer on an invalid python storage". Reading
    tensor by tensor needs memory for one tensor at a time.
    """

    _DTYPES = {
        "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
        "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
        "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
        "U16": "uint16", "U32": "uint32", "U64": "uint64",
    }

    class _Slice:
        def __init__(self, info):
            self._info = info

        def get_shape(self):
            return list(self._info["shape"])

        def get_dtype(self):
            return self._info["dtype"]

    def __init__(self, filename, framework="pt", device="cpu"):
        import json as _json
        import struct

        self._device = str(device) if device is not None else "cpu"
        self._file = open(filename, "rb", buffering=0)
        try:
            (header_len,) = struct.unpack("<Q", self._file.read(8))
            header = _json.loads(self._file.read(header_len))
        except Exception:
            self._file.close()
            raise
        self._meta = header.pop("__metadata__", None)
        self._index = header
        self._base = 8 + header_len

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        self._file.close()

    def keys(self):
        return list(self._index.keys())

    def metadata(self):
        return dict(self._meta) if self._meta is not None else None

    def get_slice(self, name):
        return self._Slice(self._index[name])

    def get_tensor(self, name):
        import torch

        info = self._index[name]
        start, end = info["data_offsets"]
        dtype = getattr(torch, self._DTYPES[info["dtype"]])
        shape = tuple(info["shape"])
        raw = torch.empty(end - start, dtype=torch.uint8)
        if end > start:
            self._file.seek(self._base + start)
            view = memoryview(raw.numpy())
            filled = 0
            while filled < len(view):
                got = self._file.readinto(view[filled:])
                if not got:
                    raise OSError(f"{name}: the file ended early")
                filled += got
        tensor = raw.view(dtype).reshape(shape)
        return tensor if self._device == "cpu" else tensor.to(self._device)


def install_streaming_safetensors() -> None:
    """Make every ``safetensors.safe_open`` call made after this point read tensor by tensor.

    Call it after anything that must keep the original (transformers) has been imported and before the
    LTX libraries are, since some of them bind ``safe_open`` at import time. Opt out with
    ``CLIPFORGE_MMAP_WEIGHTS=1``.
    """
    if os.environ.get("CLIPFORGE_MMAP_WEIGHTS") == "1":
        return
    import safetensors

    safetensors.safe_open = StreamingSafeOpen


SCENE_ATTEMPTS = 3


def is_retryable(exc: BaseException) -> bool:
    """Failures worth redoing the scene for: the video library occasionally fails while reloading
    weights between windows ("invalid python storage"). Running out of memory is not transient,
    and bad input (ValueError) never fixes itself."""
    if isinstance(exc, (ValueError, KeyboardInterrupt, SystemExit)):
        return False
    return "out of memory" not in str(exc).lower()


def run_with_retries(run, attempts: int = SCENE_ATTEMPTS, on_retry=None, sleep=time.sleep) -> None:
    """Call ``run()``; on a retryable failure call ``on_retry(attempt, exc)`` and try again."""
    for attempt in range(1, attempts + 1):
        try:
            run()
            return
        except BaseException as exc:  # noqa: BLE001 - decided by is_retryable
            if attempt >= attempts or not is_retryable(exc):
                raise
            if on_retry:
                on_retry(attempt, exc)
            sleep(5)


def generate_ltx(spec: dict) -> None:
    """LTX-2.3 distilled through Lightricks' own pipeline CLI entry point (one call per scene).

    Two stages: the model draws at half the final size, then a latent upscaler doubles it and a
    short second pass refines it, which is what gives native 1080p instead of an enlarged 720p.
    """
    _add_libs()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available to PyTorch. Check the NVIDIA driver, then reinstall the generator.")
    checkpoint, upsampler, gemma_root = prepare_ltx_files(spec)
    patch_tqdm_progress()
    emit(event="loading", message="Loading the model...")
    import transformers  # noqa: F401  (keeps its own safe_open: it is bound at import)

    install_streaming_safetensors()
    from ltx_pipelines import distilled

    out_dir = spec["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    previous = None
    start_image = spec.get("start_image")
    for idx, scene in enumerate(spec["scenes"]):
        out_path = os.path.join(out_dir, f"scene_{idx:02d}.mp4")
        argv = [
            "ltx_pipelines.distilled",
            "--distilled-checkpoint-path", checkpoint, "--gemma-root", gemma_root,
            "--spatial-upsampler-path", upsampler,
            "--prompt", scene["prompt"], "--seed", str(int(scene["seed"])),
            "--height", str(spec["height"]), "--width", str(spec["width"]),
            "--num-frames", str(int(scene["frames"])), "--frame-rate", str(spec["fps"]),
            "--output-path", out_path,
            "--offload", spec.get("offload", "cpu"), "--quantization", spec.get("quantization", "fp8-cast"),
        ]
        window, carry = int(spec.get("window_frames", 97)), int(spec.get("carry_frames", 25))
        if int(scene["frames"]) > window:
            # Generated in overlapping windows that are blended together: far less GPU memory
            # per pass, which is what keeps 1080p from spilling out of VRAM.
            argv += ["--chunk-pixel-frames", str(window), "--chunk-carry-frames", str(carry)]
        if scene.get("image"):
            argv += ["--image", scene["image"], "0", "1.0"]  # the scene starts from the user's photo
        elif idx == 0 and start_image:
            argv += ["--image", start_image, "0", "1.0"]  # continue from the previous episode
        elif previous is not None and spec.get("continuity"):
            png = os.path.join(out_dir, f"start_{idx:02d}.png")
            last_frame_png(spec["ffmpeg"], previous, png)
            argv += ["--image", png, "0", "1.0"]
        emit(event="scene_start", scene=idx)
        started = time.time()

        def run_scene(argv=argv):
            sys.argv = argv
            distilled.main()

        def before_retry(attempt, exc, idx=idx, out_path=out_path):
            traceback.print_exc()
            emit(event="warning", message=f"Scene {idx + 1} failed ({type(exc).__name__}: {exc}); trying again ({attempt}/{SCENE_ATTEMPTS - 1}).")
            try:
                os.remove(out_path)
            except OSError:
                pass
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            emit(event="scene_start", scene=idx)   # progress restarts for this scene

        run_with_retries(run_scene, on_retry=before_retry)
        if not os.path.exists(out_path):
            raise RuntimeError("The model finished without writing the scene.")
        previous = out_path
        emit(event="scene_done", scene=idx, file=out_path, seconds=round(time.time() - started, 1))
        torch.cuda.empty_cache()
    emit(event="done")


def generate(spec: dict) -> None:
    (generate_ltx if spec.get("engine_kind") == "ltx" else generate_wan)(spec)


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--probe":
        try:
            probe()
            return 0
        except Exception as exc:  # noqa: BLE001
            emit(event="error", message=f"{type(exc).__name__}: {exc}")
            return 1
    if len(sys.argv) < 2:
        print("usage: videogen_worker.py spec.json | --probe", file=sys.stderr)
        return 2
    with open(sys.argv[1], encoding="utf-8") as f:
        spec = json.load(f)
    try:
        generate(spec)
        return 0
    except Exception as exc:  # noqa: BLE001 - reported to the server, details go to stderr
        traceback.print_exc()
        message = f"{type(exc).__name__}: {exc}"
        if "out of memory" in str(exc).lower():
            message = "The GPU ran out of memory. Try the Draft quality or shorter scenes. (" + message + ")"
        elif "invalid python storage" in str(exc).lower():
            message = ("The video library hit an intermittent memory error while reloading the model, even after "
                       "retrying. Close other heavy programs and generate again. (" + message + ")")
        emit(event="error", message=message)
        return 1


if __name__ == "__main__":
    sys.exit(main())
