"""Rescore archived Adaptive LIME masks against the same lesion references."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from verify_lime_evidence import INPUTS, ROOT, overlap, read

sys.path.insert(0, str(INPUTS / "source"))
from lime_mask_math import random_area_mask


ARCHIVE = ROOT / "kaggle_lime_v2"
OUTPUT = ROOT / "lime_leaf_roi_20261117"
N_CONTROLS = 20
EXAMPLES = ("LF0004", "LF0002", "LF0001")


def foreground(rgb, frame):
    nonblack = np.any(rgb != 0, axis=2) & frame
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        nonblack.astype(np.uint8), connectivity=8
    )
    if count == 1:
        raise ValueError("Image has no nonblack component")
    largest = labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    padded = np.pad(largest.astype(np.uint8), 1)
    cv2.floodFill(padded, None, (0, 0), 2, flags=4)
    return (padded[1:-1, 1:-1] != 2) & frame


def scores(mask, controls, reference):
    iou, dice = overlap(mask, reference)
    control_iou, control_dice = overlap(controls, reference)
    intersection = int(np.count_nonzero(mask & reference))
    area = int(mask.sum())
    return {
        "iou": float(iou),
        "dice": float(dice),
        "control_iou": float(control_iou.mean()),
        "control_dice": float(control_dice.mean()),
        "precision": intersection / area if area else 0.0,
        "recall": intersection / int(reference.sum()),
    }


def mask_panel(rgb, mask=None, lesion=None, roi=None):
    rgb = rgb.copy()
    if mask is not None:
        rgb[mask] = np.rint(rgb[mask] * 0.48 + np.array([248, 168, 33]) * 0.52)
    if roi is not None:
        contours, _ = cv2.findContours(roi.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (67, 224, 137), 1)
    if lesion is not None:
        contours, _ = cv2.findContours(lesion.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, contours, -1, (0, 230, 255), 1)
    return Image.fromarray(rgb)


def save_examples(examples):
    width, height = 757, 855
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    regular = ImageFont.truetype("arial.ttf", 15)
    bold = ImageFont.truetype("arialbd.ttf", 18)
    draw.text((16, 12), "Cùng ba ảnh trong Hình 4 · Adaptive seed 42", font=bold, fill="#17272e")
    for index, label in enumerate(("Vùng lá tự động", "LIME gốc", "LIME giới hạn trong lá")):
        draw.text((16 + index * 245, 45), label, font=regular, fill="#17272e")
    for row, identifier in enumerate(EXAMPLES):
        rgb, before, after, lesion, roi, entry = examples[identifier]
        y = 68 + row * 250
        panels = (
            mask_panel(rgb, lesion=lesion, roi=roi),
            mask_panel(rgb, mask=before, lesion=lesion),
            mask_panel(rgb, mask=after, lesion=lesion),
        )
        for col, panel in enumerate(panels):
            sheet.paste(panel, (16 + col * 245, y))
        draw.text((16, y + 227), identifier, font=regular, fill="#17272e")
        for col, name in enumerate(("full_frame", "leaf_roi"), 1):
            result = entry[name]
            label = f"IoU {result['iou']:.3f}  /  Dice {result['dice']:.3f}".replace(".", ",")
            draw.text((16 + col * 245, y + 227), label, font=regular, fill="#17272e")
    draw.text((16, 826), "Xanh lá: biên ROI  ·  Xanh lam: tham chiếu  ·  Vàng: LIME", font=regular, fill="#17272e")
    sheet.save(OUTPUT / "so_sanh_hinh_4.png")


def summarize(rows):
    metrics = {
        name: {key: float(np.mean([row[name][key] for row in rows])) for key in rows[0][name]}
        for name in ("full_frame", "leaf_roi")
    }
    changes = {
        key: np.array([row["leaf_roi"][key] - row["full_frame"][key] for row in rows])
        for key in ("iou", "dice")
    }
    return {
        "n": len(rows),
        **metrics,
        "mean_change": {key: float(delta.mean()) for key, delta in changes.items()},
        "better_unchanged_worse": {
            key: [int((delta > 1e-12).sum()), int((abs(delta) <= 1e-12).sum()), int((delta < -1e-12).sum())]
            for key, delta in changes.items()
        },
        "mask_area_full_frame_mean_pixels": float(np.mean([row["full_area"] for row in rows])),
        "mask_area_leaf_roi_mean_pixels": float(np.mean([row["clipped_area"] for row in rows])),
        "empty_masks_leaf_roi": sum(row["clipped_area"] == 0 for row in rows),
    }


def main():
    protocol = read(INPUTS / "PROTOCOL.json")
    jobs = read(ARCHIVE / "summary.json")["models"]
    assert [job["seed"] for job in jobs] == protocol["xai_seeds"] == [42, 123, 2026]
    with np.load(INPUTS / "SCORING_MASK_ARRAYS.npz", allow_pickle=False) as data:
        references = dict(zip(map(str, data["annotation_ids"]), data["human_masks"]))
    per_case, by_seed, examples, coverage = [], {}, {}, []
    for case in protocol["cases"]:
        identifier = case["annotation_id"]
        reference = references.get(identifier)
        scored = reference is not None and reference.any()
        with np.load(INPUTS / case["file"], allow_pickle=False) as source:
            assert str(source["image_sha256"]) == case["image_sha256"]
            rgb, frame, segments = source["boxed_rgb"], source["roi"], source["segments"]
        roi = foreground(rgb, frame)
        assert 0 < roi.sum() <= frame.sum()
        coverage.append({
            "image": identifier,
            "primary": case["primary"],
            "foreground_pixels": int(roi.sum()),
            "reference_pixels": int(reference.sum()) if scored else 0,
            "reference_pixels_outside": int((reference & ~roi).sum()) if scored else 0,
        })
        for job in jobs:
            folder = ARCHIVE / job["id"] / "xai"
            record = read(folder / f"{identifier}.json")
            source = folder / f"{identifier}.npz"
            assert hashlib.sha256(source.read_bytes()).hexdigest() == record["arrays_sha256"]
            assert record["seed"] == job["seed"] and record["image_sha256"] == case["image_sha256"]
            with np.load(source, allow_pickle=False) as evidence:
                original = evidence["lime_mask"].astype(bool)
                archived_controls = evidence["random_masks"].astype(bool)
            clipped = original & roi
            area = int(clipped.sum())
            rng = np.random.default_rng(case["random_seed"])
            controls = np.stack([random_area_mask(segments, roi, area, rng) for _ in range(N_CONTROLS)])
            assert np.all(controls.sum(axis=(1, 2)) == area) and not np.any(controls & ~roi)
            assert np.all(archived_controls.sum(axis=(1, 2)) == original.sum())
            entry = {
                "image": identifier,
                "image_id": case["image_id"],
                "seed": job["seed"],
                "primary": case["primary"],
                "reference_status": case["status"],
                "full_area": int(original.sum()),
                "clipped_area": area,
            }
            if scored:
                entry["full_frame"] = scores(original, archived_controls, reference)
                entry["leaf_roi"] = scores(clipped, controls, reference)
                assert np.isclose(entry["full_frame"]["iou"], record["spatial"]["iou"])
                assert np.isclose(entry["full_frame"]["dice"], record["spatial"]["dice"])
                if job["seed"] == 42 and identifier in EXAMPLES:
                    examples[identifier] = (rgb, original, clipped, reference, roi, entry)
            per_case.append(entry)
    for job in jobs:
        rows = [row for row in per_case if row["seed"] == job["seed"] and "leaf_roi" in row]
        primary = summarize([row for row in rows if row["primary"]])
        assert primary["n"] == 188
        assert all(np.isclose(primary["full_frame"][key], job["metrics"][key])
                   for key in primary["full_frame"])
        by_seed[str(job["seed"])] = {"primary": primary, "additional": summarize(
            [row for row in rows if not row["primary"]]
        )}
    assert len(per_case) == 792 and len(coverage) == 264
    primary_coverage = [row for row in coverage if row["primary"] and row["reference_pixels"]]
    mean = {
        name: {key: float(np.mean([seed["primary"][name][key] for seed in by_seed.values()]))
               for key in by_seed["42"]["primary"][name]}
        for name in ("full_frame", "leaf_roi")
    }
    result = {
        "protocol": {
            "input": "Archived Kaggle Adaptive LIME; mask intersection only, no inference.",
            "roi": "Largest 8-connected nonblack RGB component; fill enclosed holes (4-connected background).",
            "reference": "Original full-frame human lesion mask; treat lesion pixels outside leaf ROI as misses.",
            "controls": "20 per image and seed; archived Quickshift labels clipped to the same ROI; "
                        "archived per-image PCG64 seed restarted; match clipped LIME pixel count exactly.",
            "versions": {"numpy": np.__version__, "opencv": cv2.__version__},
        },
        "by_seed": by_seed,
        "primary_seed_mean": mean,
        "primary_foreground_audit": {
            "images_with_reference_outside": sum(row["reference_pixels_outside"] > 0 for row in primary_coverage),
            "reference_pixels_outside": sum(row["reference_pixels_outside"] for row in primary_coverage),
            "reference_pixels_total": sum(row["reference_pixels"] for row in primary_coverage),
        },
        "coverage_by_image": coverage,
        "per_case": per_case,
    }
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "ket_qua_lime_vung_la.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )
    save_examples(examples)
    print(json.dumps({key: result[key] for key in (
        "by_seed", "primary_seed_mean", "primary_foreground_audit"
    )}, indent=2))


if __name__ == "__main__":
    main()
