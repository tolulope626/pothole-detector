import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS = ["train", "valid", "test"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

RF_PATTERN = re.compile(r"^(.*)\.rf\.[0-9a-fA-F]+$")


def source_id(stem: str) -> str:
    m = RF_PATTERN.match(stem)
    return m.group(1) if m else stem


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_labels(label_path: Path, n_classes: int):
    # return (boxes, problems). boxes: list of (cls, xc, yc, w, h).
    boxes, problems = [], []
    if not label_path.exists():
        return boxes, problems
    for i, line in enumerate(label_path.read_text().splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            problems.append(f"line {i}: {len(parts)} values (polygon or malformed)")
            continue
        try:
            cls = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:])
        except ValueError:
            problems.append(f"line {i}: not numeric")
            continue
        if not 0 <= cls < n_classes:
            problems.append(f"line {i}: class {cls} out of range")
        if not all(0.0 <= v <= 1.0 for v in (xc, yc, w, h)) or w <= 0 or h <= 0:
            problems.append(f"line {i}: coordinates outside [0, 1] or zero size")
        boxes.append((cls, xc, yc, w, h))
    return boxes, problems


def percentiles(values, ps=(0, 5, 25, 50, 75, 95, 100)):
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {f"p{p}": round(float(np.percentile(arr, p)), 4) for p in ps}


def draw_tile(img_path: Path, boxes, tile: int, label: str):
    img = cv2.imread(str(img_path))
    if img is None:
        img = np.zeros((tile, tile, 3), np.uint8)
    h, w = img.shape[:2]
    for _, xc, yc, bw, bh in boxes:
        x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
        x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), max(2, w // 300))
    header = 22
    scale = min(tile / w, (tile - header) / h)
    img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))
    canvas = np.full((tile, tile, 3), 40, np.uint8)
    canvas[header : header + img.shape[0], : img.shape[1]] = img
    cv2.rectangle(canvas, (0, 0), (tile, header), (0, 0, 0), -1)
    cv2.putText(canvas, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return canvas


def save_contact_sheets(rows, out_dir: Path, split: str, n_sheets: int, grid: int, tile: int, seed: int):
    rng = random.Random(seed)
    sample = rows[:]
    rng.shuffle(sample)
    per_sheet = grid * grid
    for s in range(n_sheets):
        chunk = sample[s * per_sheet : (s + 1) * per_sheet]
        if not chunk:
            break
        tiles = [draw_tile(r["_path"], r["_boxes"], tile, f'{r["index"]} | {r["n_boxes"]} box') for r in chunk]
        while len(tiles) < per_sheet:
            tiles.append(np.full((tile, tile, 3), 40, np.uint8))
        sheet = np.vstack([np.hstack(tiles[r * grid : (r + 1) * grid]) for r in range(grid)])
        cv2.imwrite(str(out_dir / f"sheet_{split}_{s + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/public/raw", help="dataset root containing data.yaml")
    ap.add_argument("--out", default="results/public_inspection")
    ap.add_argument("--sheets", type=int, default=3, help="contact sheets per split")
    ap.add_argument("--grid", type=int, default=5, help="tiles per row/column on a sheet")
    ap.add_argument("--tile", type=int, default=320, help="tile size in pixels")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data_root = (PROJECT_ROOT / args.data).resolve()
    out_dir = (PROJECT_ROOT / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = yaml.safe_load((data_root / "data.yaml").read_text())
    names = meta["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    n_classes = len(names)

    summary = {"data_root": str(data_root), "classes": names, "splits": {}}
    all_rows = []
    sources_by_split = defaultdict(set)
    hashes_by_split = defaultdict(dict)
    problem_examples = []

    for split in SPLITS:
        img_dir = data_root / split / "images"
        lbl_dir = data_root / split / "labels"
        if not img_dir.exists():
            continue
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        label_files = {p.stem for p in lbl_dir.glob("*.txt")} if lbl_dir.exists() else set()
        image_stems = {p.stem for p in images}

        class_counts = Counter()
        boxes_per_image, widths, heights, box_sqrt_area, box_aspect = [], [], [], [], []
        n_missing_label = n_empty = n_bad_images = 0
        copies_per_source = Counter()
        rows = []

        for idx, img_path in enumerate(images):
            boxes, problems = read_labels(lbl_dir / f"{img_path.stem}.txt", n_classes)
            if img_path.stem not in label_files:
                n_missing_label += 1
            elif not boxes:
                n_empty += 1
            for p in problems:
                if len(problem_examples) < 20:
                    problem_examples.append(f"{split}/{img_path.name}: {p}")
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
            except Exception:
                n_bad_images += 1
                w = h = 0
            src = source_id(img_path.stem)
            copies_per_source[src] += 1
            sources_by_split[split].add(src)
            hashes_by_split[split][file_md5(img_path)] = img_path.name

            for cls, _, _, bw, bh in boxes:
                class_counts[names[cls] if 0 <= cls < n_classes else f"invalid_{cls}"] += 1
                box_sqrt_area.append((bw * bh) ** 0.5)
                if bh > 0:
                    box_aspect.append(bw * w / (bh * h) if h else 0)
            boxes_per_image.append(len(boxes))
            widths.append(w)
            heights.append(h)
            row = {
                "split": split,
                "index": f"{split[:2]}{idx:05d}",
                "file": img_path.name,
                "source_id": src,
                "width": w,
                "height": h,
                "n_boxes": len(boxes),
                "n_label_problems": len(problems),
                "_path": img_path,
                "_boxes": boxes,
            }
            rows.append(row)

        summary["splits"][split] = {
            "images": len(images),
            "boxes": int(sum(boxes_per_image)),
            "boxes_by_class": dict(class_counts),
            "images_without_label_file": n_missing_label,
            "images_with_empty_label_file": n_empty,
            "label_files_without_image": len(label_files - image_stems),
            "unreadable_images": n_bad_images,
            "boxes_per_image": percentiles(boxes_per_image),
            "image_size_counts": {f"{w}x{h}": c for (w, h), c in Counter(zip(widths, heights)).most_common(10)},
            "box_sqrt_area_fraction_of_image": percentiles(box_sqrt_area),
            "box_aspect_w_over_h": percentiles(box_aspect),
            "unique_source_images": len(copies_per_source),
            "max_copies_of_one_source": max(copies_per_source.values(), default=0),
        }
        save_contact_sheets(rows, out_dir, split, args.sheets, args.grid, args.tile, args.seed)
        all_rows.extend(rows)

    # Leakage between splits: same Roboflow source image, or byte-identical files.
    leakage = {}
    present = [s for s in SPLITS if s in summary["splits"]]
    for i, a in enumerate(present):
        for b in present[i + 1 :]:
            leakage[f"{a}-{b}"] = {
                "shared_source_ids": len(sources_by_split[a] & sources_by_split[b]),
                "identical_files": len(hashes_by_split[a].keys() & hashes_by_split[b].keys()),
            }
    summary["cross_split_leakage"] = leakage
    summary["label_problem_examples"] = problem_examples

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / "images.csv", "w", newline="") as f:
        fields = [k for k in all_rows[0] if not k.startswith("_")] if all_rows else []
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    # Console report
    print(f"Classes ({n_classes}): {names}")
    for split, s in summary["splits"].items():
        print(f"\n[{split}] {s['images']} images, {s['boxes']} boxes {s['boxes_by_class']}")
        print(f"  no label file: {s['images_without_label_file']}, empty labels: {s['images_with_empty_label_file']}, "
              f"unreadable: {s['unreadable_images']}")
        print(f"  unique source images: {s['unique_source_images']} (max copies of one: {s['max_copies_of_one_source']})")
        print(f"  boxes/image: {s['boxes_per_image']}")
        print(f"  box size (sqrt area fraction): {s['box_sqrt_area_fraction_of_image']}")
        print(f"  most common image sizes: {s['image_size_counts']}")
    print(f"\nCross-split leakage: {leakage}")
    if problem_examples:
        print(f"\nLabel problems (first {len(problem_examples)}):")
        for p in problem_examples:
            print("  " + p)
    print(f"\nSaved summary.json, images.csv and contact sheets to {out_dir}")


if __name__ == "__main__":
    main()