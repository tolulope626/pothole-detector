import argparse                                                 # reads the command-line options
import csv                                                      # writes images.csv
import hashlib                                                  # MD5 fingerprints for duplicates
import json                                                     # writes summary.json
import random                                                   # seeded shuffle for the contact sheets
import re                                                       # filename patterns
from collections import Counter, defaultdict                    # counting and grouping helpers
from pathlib import Path                                        # file paths that work on any OS

import cv2                                                      # OpenCV: draws boxes and saves images
import numpy as np                                              # number arrays and percentiles
import yaml                                                     # reads data.yaml
from PIL import Image                                           # reads image sizes quickly

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
SPLITS = ["train", "valid", "test"]                             # Roboflow's folder names
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}         # file types counted as images
# Roboflow names exported files "<original>_<ext>.rf.<hash>.<ext>". Augmented
# copies of one source image share the part before ".rf.".
RF_PATTERN = re.compile(r"^(.*)\.rf\.[0-9a-fA-F]+$")            # captures the original name before .rf.<hash>


def source_id(stem: str) -> str:
    # original photo name, with Roboflow's ".rf.<hash>" ending removed
    # inputs:
    #   stem: an image's file name without the extension
    m = RF_PATTERN.match(stem)                                  # try to match the Roboflow ending
    return m.group(1) if m else stem                            # original name if matched, else the name unchanged


def file_md5(path: Path) -> str:
    # fingerprint of a file's exact bytes, read 1 MB at a time to keep memory small
    # inputs:
    #   path: the file to fingerprint
    h = hashlib.md5()                                           # start an empty fingerprint
    with open(path, "rb") as f:                                 # "rb" = read raw bytes
        for chunk in iter(lambda: f.read(1 << 20), b""):        # 1 << 20 = 1 MB; stops at the empty end-of-file
            h.update(chunk)                                     # add each chunk to the fingerprint
    return h.hexdigest()                                        # the fingerprint as text


def read_labels(label_path: Path, n_classes: int):
    # returns (boxes, problems); boxes is a list of (cls, xc, yc, w, h)
    # inputs:
    #   label_path: path to one image's YOLO .txt label file
    #   n_classes: number of classes in data.yaml
    boxes, problems = [], []                                    # start with no boxes and no problems
    if not label_path.exists():                                 # no label file = no boxes
        return boxes, problems
    for i, line in enumerate(label_path.read_text().splitlines(), 1):  # each line is one box; numbering starts at 1
        parts = line.split()                                    # split the line into its values
        if not parts:                                           # skip blank lines
            continue
        if len(parts) != 5:                                     # a YOLO box line has exactly 5 values
            problems.append(f"line {i}: {len(parts)} values (polygon or malformed)")
            continue
        try:
            cls = int(float(parts[0]))                          # class number (some exports write 0.0)
            xc, yc, w, h = map(float, parts[1:])                # box centre, width, height
        except ValueError:
            problems.append(f"line {i}: not numeric")           # e.g. a letter where a number should be
            continue
        if not 0 <= cls < n_classes:                            # class number must exist in data.yaml
            problems.append(f"line {i}: class {cls} out of range")
        if not all(0.0 <= v <= 1.0 for v in (xc, yc, w, h)) or w <= 0 or h <= 0:   # coordinates are fractions of the image
            problems.append(f"line {i}: coordinates outside [0, 1] or zero size")
        boxes.append((cls, xc, yc, w, h))                       # keep the box even if it has a problem
    return boxes, problems


def percentiles(values, ps=(0, 5, 25, 50, 75, 95, 100)):
    # summarises a list of numbers by its min, 5th, 25th, 50th, 75th, 95th percentile and max
    # inputs:
    #   values: a list of numbers, e.g. every box's size
    #   ps: which percentiles to report (default: min to max)
    if not values:                                              # nothing to summarise
        return {}
    arr = np.asarray(values, dtype=float)                       # list -> NumPy array
    return {f"p{p}": round(float(np.percentile(arr, p)), 4) for p in ps}  # e.g. {'p50': 0.12}


def draw_tile(img_path: Path, boxes, tile: int, label: str):
    # one contact-sheet tile: the image with its boxes drawn, shrunk to fit, with a header label
    # inputs:
    #   img_path: path to the image
    #   boxes: its boxes, each (cls, xc, yc, w, h)
    #   tile: tile size in pixels (320)
    #   label: text for the header strip
    img = cv2.imread(str(img_path))                             # load the image
    if img is None:                                             # unreadable image -> black tile
        img = np.zeros((tile, tile, 3), np.uint8)
    h, w = img.shape[:2]                                        # image height and width in pixels
    for _, xc, yc, bw, bh in boxes:                             # box fractions -> pixel corners
        x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
        x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), max(2, w // 300))  # green box, thicker on big images
    header = 22                                                 # pixels reserved for the label strip
    scale = min(tile / w, (tile - header) / h)                  # shrink without distorting
    img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))))  # resize the image to fit the tile
    canvas = np.full((tile, tile, 3), 40, np.uint8)             # dark grey background
    canvas[header : header + img.shape[0], : img.shape[1]] = img  # paste the image under the label strip
    cv2.rectangle(canvas, (0, 0), (tile, header), (0, 0, 0), -1)  # black label strip
    cv2.putText(canvas, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)  # white label text
    return canvas


def save_contact_sheets(rows, out_dir: Path, split: str, n_sheets: int, grid: int, tile: int, seed: int):
    # saves grids of random images (same sample every run, thanks to the seed)
    # inputs:
    #   rows: this split's image rows (with _path and _boxes)
    #   out_dir: folder to save the sheets in
    #   split: 'train', 'valid' or 'test' (used in the file name)
    #   n_sheets: how many sheets to make (3)
    #   grid: tiles per row and column (5)
    #   tile: tile size in pixels (320)
    #   seed: fixes which images are picked (0)
    rng = random.Random(seed)                                   # seeded, so the same images every run
    sample = rows[:]                                            # copy, so the original list keeps its order
    rng.shuffle(sample)                                         # random order
    per_sheet = grid * grid                                     # tiles on one sheet, e.g. 5 x 5 = 25
    for s in range(n_sheets):                                   # one loop per sheet
        chunk = sample[s * per_sheet : (s + 1) * per_sheet]     # the images for this sheet
        if not chunk:                                           # ran out of images
            break
        tiles = [draw_tile(r["_path"], r["_boxes"], tile, f'{r["index"]} | {r["n_boxes"]} box') for r in chunk]  # one tile per image
        while len(tiles) < per_sheet:                           # pad the last sheet with blank tiles
            tiles.append(np.full((tile, tile, 3), 40, np.uint8))
        sheet = np.vstack([np.hstack(tiles[r * grid : (r + 1) * grid]) for r in range(grid)])   # rows of tiles stacked
        cv2.imwrite(str(out_dir / f"sheet_{split}_{s + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])  # save the sheet as a JPEG


def main() -> None:
    # inspects every split, then writes summary.json, images.csv and the contact sheets
    ap = argparse.ArgumentParser(description="Inspect a YOLO-format dataset before using it.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/public/raw", help="dataset root containing data.yaml")  # which dataset to inspect
    ap.add_argument("--out", default="results/public_inspection")  # where to save the results
    ap.add_argument("--sheets", type=int, default=3, help="contact sheets per split")
    ap.add_argument("--grid", type=int, default=5, help="tiles per row/column on a sheet")
    ap.add_argument("--tile", type=int, default=320, help="tile size in pixels")
    ap.add_argument("--seed", type=int, default=0)              # seed for the contact-sheet sample
    args = ap.parse_args()

    data_root = (PROJECT_ROOT / args.data).resolve()            # full path to the dataset
    out_dir = (PROJECT_ROOT / args.out).resolve()               # full path to the output folder
    out_dir.mkdir(parents=True, exist_ok=True)                  # create it if needed

    meta = yaml.safe_load((data_root / "data.yaml").read_text())  # the dataset's settings file
    names = meta["names"]                                       # class names
    names = list(names.values()) if isinstance(names, dict) else list(names)   # names can be a dict or a list
    n_classes = len(names)                                      # number of classes

    summary = {"data_root": str(data_root), "classes": names, "splits": {}}  # everything that goes into summary.json
    all_rows = []                                               # rows for images.csv, all splits
    sources_by_split = defaultdict(set)                         # original photo names seen in each split
    hashes_by_split = defaultdict(dict)                         # file fingerprints seen in each split
    problem_examples = []                                       # examples of broken label lines

    for split in SPLITS:                                        # inspect one split at a time
        img_dir = data_root / split / "images"                  # this split's images
        lbl_dir = data_root / split / "labels"                  # this split's labels
        if not img_dir.exists():                                # split missing in this dataset
            continue                                            # skip it
        images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)  # every image, sorted
        label_files = {p.stem for p in lbl_dir.glob("*.txt")} if lbl_dir.exists() else set()  # names of all label files
        image_stems = {p.stem for p in images}                  # names of all images

        class_counts = Counter()                                # boxes per class
        boxes_per_image, widths, heights, box_sqrt_area, box_aspect = [], [], [], [], []  # lists for the statistics
        n_missing_label = n_empty = n_bad_images = 0            # counters for problems
        copies_per_source = Counter()                           # how many augmented copies of each original
        rows = []                                               # rows for this split

        for idx, img_path in enumerate(images):                 # one image at a time
            boxes, problems = read_labels(lbl_dir / f"{img_path.stem}.txt", n_classes)  # its boxes and any label problems
            if img_path.stem not in label_files:                # image has no label file
                n_missing_label += 1                            # count it
            elif not boxes:                                     # label file exists but is empty
                n_empty += 1                                    # count it
            for p in problems:                                  # keep the first 20 problems as examples
                if len(problem_examples) < 20:
                    problem_examples.append(f"{split}/{img_path.name}: {p}")
            try:
                with Image.open(img_path) as im:                # reads the size from the header only
                    w, h = im.size                              # width and height in pixels
            except Exception:                                   # file could not be opened
                n_bad_images += 1                               # count it
                w = h = 0                                       # unknown size
            src = source_id(img_path.stem)                      # original photo name
            copies_per_source[src] += 1                         # count copies of each original
            sources_by_split[split].add(src)                    # for the leakage check
            hashes_by_split[split][file_md5(img_path)] = img_path.name  # for the duplicate check

            for cls, _, _, bw, bh in boxes:                     # statistics for each box
                class_counts[names[cls] if 0 <= cls < n_classes else f"invalid_{cls}"] += 1  # count boxes per class name
                box_sqrt_area.append((bw * bh) ** 0.5)          # box size as a length (fraction of the image)
                if bh > 0:                                      # avoid dividing by zero
                    box_aspect.append(bw * w / (bh * h) if h else 0)  # box width / height in pixels
            boxes_per_image.append(len(boxes))                  # boxes in this image
            widths.append(w)                                    # image width
            heights.append(h)                                   # image height
            row = {                                             # one row of images.csv
                "split": split,
                "index": f"{split[:2]}{idx:05d}",
                "file": img_path.name,
                "source_id": src,
                "width": w,
                "height": h,
                "n_boxes": len(boxes),
                "n_label_problems": len(problems),
                "_path": img_path,                              # "_" fields are used internally, not saved
                "_boxes": boxes,
            }
            rows.append(row)                                    # keep the row

        summary["splits"][split] = {                            # this split's summary numbers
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
        save_contact_sheets(rows, out_dir, split, args.sheets, args.grid, args.tile, args.seed)  # save this split's contact sheets
        all_rows.extend(rows)                                   # add this split's rows to the total

    # leakage between splits: same Roboflow source image, or byte-identical files
    leakage = {}                                                # pair of splits -> counts
    present = [s for s in SPLITS if s in summary["splits"]]     # splits that exist in this dataset
    for i, a in enumerate(present):                             # each split...
        for b in present[i + 1 :]:                              # each pair of splits once
            leakage[f"{a}-{b}"] = {
                "shared_source_ids": len(sources_by_split[a] & sources_by_split[b]),               # & = items in both
                "identical_files": len(hashes_by_split[a].keys() & hashes_by_split[b].keys()),  # same exact file in both splits
            }
    summary["cross_split_leakage"] = leakage                    # save the leakage results
    summary["label_problem_examples"] = problem_examples        # save the problem examples

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))  # save summary.json
    with open(out_dir / "images.csv", "w", newline="") as f:    # save images.csv
        fields = [k for k in all_rows[0] if not k.startswith("_")] if all_rows else []  # column names, skipping internal '_' fields
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")  # writes rows as CSV
        writer.writeheader()                                    # header row
        writer.writerows(all_rows)                              # all rows

    # console report
    print(f"Classes ({n_classes}): {names}")                    # class names
    for split, s in summary["splits"].items():                  # one block per split
        print(f"\n[{split}] {s['images']} images, {s['boxes']} boxes {s['boxes_by_class']}")
        print(f"  no label file: {s['images_without_label_file']}, empty labels: {s['images_with_empty_label_file']}, "
              f"unreadable: {s['unreadable_images']}")
        print(f"  unique source images: {s['unique_source_images']} (max copies of one: {s['max_copies_of_one_source']})")
        print(f"  boxes/image: {s['boxes_per_image']}")
        print(f"  box size (sqrt area fraction): {s['box_sqrt_area_fraction_of_image']}")
        print(f"  most common image sizes: {s['image_size_counts']}")
    print(f"\nCross-split leakage: {leakage}")                  # should be all zeros
    if problem_examples:                                        # only if there were problems
        print(f"\nLabel problems (first {len(problem_examples)}):")
        for p in problem_examples:
            print("  " + p)
    print(f"\nSaved summary.json, images.csv and contact sheets to {out_dir}")


if __name__ == "__main__":                                      # only runs main() when started as a script
    main()