"""Run fixed-checkpoint Grad-CAM and model-only benchmarks on the local CUDA GPU."""
import collections
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import time
import zipfile

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.models import efficientnet_v2_s, mobilenet_v3_large
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode, flop_registry


HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "jei_revision_20261113_r1/runtime/INPUT_PACKAGE.zip"
PACKAGE_SHA = "ae1afc758024247593d8eb48fd9560f4e84d97a37cf80707c75a27cfcf2bc73f"
MANIFEST_SHA = "57d09b82370f1fae46dde18298f352b7c4e557186868c185ecab72ce171cfc13"
DEVICE = "cuda:0"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def verified_inputs(out):
    if digest(PACKAGE.read_bytes()) != PACKAGE_SHA:
        raise ValueError("Input ZIP SHA-256 mismatch")
    root = out / "verified_inputs"
    root.mkdir()
    with zipfile.ZipFile(PACKAGE) as z:
        manifest_bytes = z.read("INPUT_MANIFEST.json")
        assert digest(manifest_bytes) == MANIFEST_SHA
        manifest = json.loads(manifest_bytes)
        entries = manifest["entries"]
        assert len(z.namelist()) == len(set(z.namelist()))
        assert set(z.namelist()) == set(entries) | {"INPUT_MANIFEST.json"}
        for name, binding in entries.items():
            path = PurePosixPath(name)
            assert not path.is_absolute() and ".." not in path.parts and ":" not in name and "\\" not in name
            data = z.read(name)
            assert len(data) == binding["bytes"] and digest(data) == binding["sha256"], name
            dest = root.joinpath(*path.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    assert digest((root / "PROTOCOL.json").read_bytes()) == manifest["protocol_sha256"]
    protocol = json.loads((root / "PROTOCOL.json").read_text(encoding="utf-8"))
    assert protocol["training_allowed"] is False and protocol["weight_updates_allowed"] is False

    # Preserve the hash-verified input copy. The local work adapter replaces only
    # the archived module's platform guard. Its model constructor and forward
    # code remain byte-for-byte identical.
    local_source = out / "local_source"
    local_source.mkdir()
    adaptations = {}
    for name in ("leafformer_locked_architecture.py", "controlled_fusion.py", "lime_mask_math.py"):
        source = (root / "source" / name).read_text(encoding="utf-8")
        if name == "controlled_fusion.py":
            guard = "assert Path('/kaggle/input').is_dir(), 'KAGGLE ONLY: do not import on the laptop'\n"
            assert source.count(guard) == 1
            source = source.replace(guard, "", 1)
            adaptations[name] = "Removed only the local copy's Kaggle path assertion"
        (local_source / name).write_text(source, encoding="utf-8")
    sys.path.insert(0, str(local_source))
    dump(out / "input_verification.json", {
        "archive_sha256": PACKAGE_SHA, "manifest_sha256": MANIFEST_SHA,
        "verified_members": len(entries), "source_adaptations": adaptations,
    })
    return root, protocol


def make_frozen_model(root, protocol, spec):
    from controlled_fusion import MODES, make_model

    data = (root / spec["file"]).read_bytes()
    assert digest(data) == spec["checkpoint"]["sha256"]
    ckpt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    assert ckpt["epoch"] == spec["epoch"]
    assert all(ckpt["job"][k] == spec[k] for k in ("job_id", "model", "seed"))
    assert all(ckpt[k] == protocol[k] for k in ("recipe_sha256", "release_sha256"))
    assert ckpt["validation"] == spec["selected_validation"]
    if spec["model"] in MODES:
        model = make_model(spec["model"], spec["seed"], num_classes=12)
    else:
        factory = {"mobilenet_v3_large": mobilenet_v3_large, "efficientnet_v2_s": efficientnet_v2_s}[spec["model"]]
        model = factory(weights=None, num_classes=12)
    model.load_state_dict(ckpt["model_state"], strict=True)
    assert all(torch.isfinite(t).all().item() for t in model.state_dict().values())
    return model.eval().requires_grad_(False).to(DEVICE)


def state_hash(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        data = tensor.detach().cpu().contiguous().numpy()
        for field in (name.encode(), str(data.dtype).encode(), str(data.shape).encode(), data.tobytes()):
            h.update(field)
    return h.hexdigest()


def logits(model, x):
    result = model(x)
    return result[0] if isinstance(result, (tuple, list)) else result


class RecordOperators(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls[str(func._overloadpacket)] += 1
        return func(*args, **(kwargs or {}))


def measure(model, dest):
    x = ((torch.arange(3 * 224 * 224, device=DEVICE) % 251).float() / 62.5 - 2).reshape(1, 3, 224, 224)
    with torch.inference_mode():
        for _ in range(100):
            logits(model, x)
        torch.cuda.synchronize()
        recorder = RecordOperators()
        with recorder, FlopCounterMode(display=False) as flop:
            output = logits(model, x)
        assert output.shape == (1, 12) and torch.isfinite(output).all()
        counts = {str(k): int(v) for k, v in flop.get_flop_counts()["Global"].items()}
        assert sum(counts.values()) == flop.get_total_flops() > 0

        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        gpu_ms, wall_ms = [], []
        for _ in range(1000):
            start = time.perf_counter()
            event_start.record()
            logits(model, x)
            event_end.record()
            event_end.synchronize()
            wall_ms.append((time.perf_counter() - start) * 1000)
            gpu_ms.append(event_start.elapsed_time(event_end))

    assert len(gpu_ms) == len(wall_ms) == 1000
    assert np.isfinite(gpu_ms).all() and min(gpu_ms) > 0
    np.savez_compressed(dest / "timings.npz", cuda_ms=gpu_ms, synchronized_host_ms=wall_ms,
                        block=np.repeat(np.arange(5), 200))
    registered = {str(op) for op in flop_registry}
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "counted_flops": int(flop.get_total_flops()), "flops_by_operator": counts,
        "uncounted_operator_calls": {k: v for k, v in recorder.calls.items() if k not in registered},
        "cuda_median_ms": float(np.median(gpu_ms)), "cuda_p95_ms": float(np.quantile(gpu_ms, .95)),
        "host_median_ms": float(np.median(wall_ms)), "host_p95_ms": float(np.quantile(wall_ms, .95)),
        "samples": 1000, "warmup": 100,
    }


def overlap(prediction, ref):
    joint = np.count_nonzero(prediction & ref)
    total = np.count_nonzero(prediction) + np.count_nonzero(ref)
    return joint / (total - joint), 2 * joint / total


def explain(model, root, cases, human, dest):
    from lime_mask_math import random_area_mask

    captured = []
    hook = model.se.register_forward_hook(lambda _m, _args, output: captured.append(output))
    results, example_maps = [], {}
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    try:
        for row in cases:
            ann = row["annotation_id"]
            with np.load(root / row["file"], allow_pickle=False) as data:
                assert str(data["image_sha256"]) == row["image_sha256"]
                assert str(data["image_id"]) == row["image_id"]
                boxed = data["boxed_rgb"]
                roi = data["roi"].astype(bool)
                segments = data["segments"]
            assert boxed.shape == (224, 224, 3) and roi.shape == (224, 224)
            normal = (boxed.astype(np.float32) / np.float32(255) - mean) / std
            x = torch.from_numpy(normal.transpose(2, 0, 1).copy()).unsqueeze(0).to(DEVICE)
            x.requires_grad_(True)
            captured.clear()
            decision = logits(model, x)
            pred = int(decision.detach().argmax(1).item())
            assert len(captured) == 1 and torch.isfinite(decision).all()
            feature = captured.pop()
            derivative, = torch.autograd.grad(decision[0, pred], feature)
            grid = (derivative.mean((2, 3), keepdim=True) * feature).sum(1, keepdim=True).relu()
            score = F.interpolate(grid, (224, 224), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
            assert np.isfinite(score).all()
            candidates = np.flatnonzero(roi.ravel() & (score.ravel() > 0))
            ranked = candidates[np.lexsort((candidates, -score.ravel()[candidates]))]
            keep = min(len(ranked), int(np.ceil(.2 * int(roi.sum()))))
            mask = np.zeros(224 * 224, dtype=bool)
            mask[ranked[:keep]] = True
            mask = mask.reshape(224, 224)
            record = {"id": ann, "primary": row["primary"], "status": row["status"],
                      "prediction": pred, "class": row["reference_class"],
                      "target_changed": pred != row["historical_target"],
                      "cam_shape": list(grid.shape[-2:]), "mask_pixels": keep, "roi_pixels": int(roi.sum())}
            ref = human.get(ann)
            if ref is not None and ref.any():
                assert not np.any(ref & ~roi)
                random = np.random.Generator(np.random.PCG64(row["random_seed"]))
                controls = [random_area_mask(segments, roi, keep, random) for _ in range(20)]
                assert all(int(m.sum()) == keep and not np.any(m & ~roi) for m in controls)
                control_scores = [overlap(m, ref) for m in controls]
                iou, dice = overlap(mask, ref)
                record.update({"iou": iou, "dice": dice, "control_iou": float(np.mean([v[0] for v in control_scores])),
                               "control_dice": float(np.mean([v[1] for v in control_scores]))})
                if row["primary"]:
                    species = row["reference_class"].split("_")[0]
                    if species not in example_maps:
                        example_maps[species] = ann
                        np.savez_compressed(dest / (species + "_example.npz"), rgb=boxed, heat=score,
                                            reference=ref, roi=roi, threshold_mask=mask)
            results.append(record)
    finally:
        hook.remove()
    dump(dest / "gradcam_cases.json", results)
    dump(dest / "gradcam_example_ids.json", example_maps)
    primary = [r for r in results if r["primary"] and "iou" in r]
    assert len(results) == 264 and sum(r["primary"] for r in results) == 240 and len(primary) == 188
    return {
        "cases": len(results), "primary_cases": 240, "scored_nonempty": len(primary),
        "empty_predictions_scored": sum(r["mask_pixels"] == 0 for r in primary),
        "maps": sorted(set(tuple(r["cam_shape"]) for r in results)),
        **{metric: float(np.mean([r[metric] for r in primary]))
           for metric in ("iou", "dice", "control_iou", "control_dice")},
    }


def main():
    out = HERE / (sys.argv[1] if len(sys.argv) > 1 else "local_run")
    resume = "--resume" in sys.argv[2:]
    if resume:
        assert not (out / "summary.json").exists()
        root = out / "verified_inputs"
        protocol = json.loads((root / "PROTOCOL.json").read_text(encoding="utf-8"))
        sys.path.insert(0, str(out / "local_source"))
    else:
        out.mkdir(exist_ok=False)
        root, protocol = verified_inputs(out)
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    env = {"os": platform.platform(), "torch": torch.__version__, "torchvision": torchvision.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "device": torch.cuda.get_device_name(0),
           "batch": 1, "dtype": "FP32", "tf32": False, "input_shape": [1, 3, 224, 224]}
    with np.load(root / "SCORING_MASK_ARRAYS.npz", allow_pickle=False) as data:
        human = dict(zip(map(str, data["annotation_ids"]), data["human_masks"]))
    assert len(human) == 261
    rows = []
    if resume:
        assert json.loads((out / "environment.json").read_text(encoding="utf-8")) == env
    else:
        dump(out / "environment.json", env)
    for spec in protocol["models"]:
        dest = out / spec["job_id"]
        if resume and (dest / "result.json").exists():
            report = json.loads((dest / "result.json").read_text(encoding="utf-8"))
            assert report["id"] == spec["job_id"] and report["checkpoint_sha256"] == spec["checkpoint"]["sha256"]
            assert report["state_sha256_before"] == report["state_sha256_after"]
            rows.append(report)
            continue
        dest.mkdir(exist_ok=resume)
        model = make_frozen_model(root, protocol, spec)
        initial = state_hash(model)
        perf = measure(model, dest)
        report = {"id": spec["job_id"], "seed": spec["seed"], "epoch": spec["epoch"],
                  "checkpoint_sha256": spec["checkpoint"]["sha256"], "benchmark": perf}
        print(spec["job_id"], "benchmark", perf["counted_flops"], perf["cuda_median_ms"], flush=True)
        if spec["xai"]:
            report["gradcam"] = explain(model, root, protocol["cases"], human, dest)
            print(spec["job_id"], "Grad-CAM", report["gradcam"], flush=True)
        final = state_hash(model)
        assert initial == final
        report["state_sha256_before"] = initial
        report["state_sha256_after"] = final
        dump(dest / "result.json", report)
        rows.append(report)
        del model
        torch.cuda.empty_cache()
    assert len(rows) == 7 and sum("gradcam" in r for r in rows) == 3
    dump(out / "summary.json", {"status": "complete", "training": False, "environment": env, "models": rows})
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
