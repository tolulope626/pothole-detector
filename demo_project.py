import csv
import os
from datetime import datetime
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
DEMO = PROJECT_ROOT / "runs" / "demo"                           # everything this script makes goes here
SEED = 0                                                        # which seed of each model is shown
CROP = "0.2,0.3,0.9,0.92"                                       # road-region zoom used for the third-party clip
MODELS = ["model1", "model2", "model3"]
PUBLIC_YAML = PROJECT_ROOT / "data" / "public" / "dashcam" / "data.yaml"
DASHCAM_YAML = PROJECT_ROOT / "data" / "dashcam_eval" / "data.yaml"
REMAKE = False                                                  # True while preparing: rebuild files even if they exist


# Helpers 

def weights(model):
    # path to the trained weights of one model (seed SEED)
    return PROJECT_ROOT / "runs" / model / f"seed{SEED}" / "weights" / "best.pt"


def first_match(folder, pattern):
    # first file in a folder matching a pattern, or None (handles odd characters in names)
    matches = sorted(Path(folder).glob(pattern))
    return matches[0] if matches else None


def open_path(path):
    # opens a file or folder with the default app; prints the path if that isn't possible
    try:
        if sys.platform == "darwin":                            # macOS
            subprocess.run(["open", str(path)])
        elif sys.platform.startswith("win"):
            os.startfile(str(path))
        else:
            subprocess.run(["xdg-open", str(path)])
    except (FileNotFoundError, OSError):
        print(f"  (open it yourself: {path})")


def heading(text):
    # prints a section title
    print(f"\n=== {text} " + "=" * max(0, 60 - len(text)))


# Results table

def show_results():
    # prints the summary table written by evaluate.py (mean ± SD across seeds)
    heading("Results (mean ± SD across seeds)")
    path = PROJECT_ROOT / "results" / "results_summary.csv"
    if not path.exists():
        print("  No results yet. Run: python scripts/evaluate.py")
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    metrics = [("mAP50", "mAP50"), ("precision", "Precision"), ("recall", "Recall"),
               ("fp_per_empty_frame", "False alarms / empty frame")]
    lines = [f"  {'test set':9s} {'model':7s} " + " ".join(f"{label:>27s}" for _, label in metrics)]
    for r in rows:
        cells = []
        for key, _ in metrics:
            mean, sd = float(r[f"{key}_mean"]), float(r[f"{key}_sd"])
            cells.append("—" if mean != mean else f"{mean:.3f} ± {sd:.3f}")   # mean != mean only for NaN
        lines.append(f"  {r['test_set']:9s} {r['model']:7s} " + " ".join(f"{c:>27s}" for c in cells))
    print("\n".join(lines))
    saved = PROJECT_ROOT / "results" / "results_table.txt"     # a copy on disk, as a backup for the demo
    saved.write_text(f"Results (mean ± SD across seeds), {datetime.now():%Y-%m-%d %H:%M}\n" + "\n".join(lines) + "\n")
    print(f"  (saved to {saved.relative_to(PROJECT_ROOT)})")


# Scale gap

def box_sizes(label_dir, width, height):
    # pothole sizes in pixels as the model sees them (image resized to 640 on its longer side)
    sizes = []
    for f in Path(label_dir).glob("*.txt"):
        for line in f.read_text().splitlines():
            if line.strip():
                _, _, _, w, h = map(float, line.split())
                sizes.append((w * width * h * height) ** 0.5)
    return sizes


def show_scale_gap():
    # prints the box-size comparison between public and dashcam data
    heading("Why it fails: pothole size at the model's input (640 px)")
    sets = [("Public train", PROJECT_ROOT / "data/public/dashcam/train/labels", (640, 640)),
            ("Dashcam val", PROJECT_ROOT / "data/dashcam_eval/val/labels", (640, 360)),
            ("Dashcam test", PROJECT_ROOT / "data/dashcam_eval/test/labels", (640, 360))]
    for name, folder, size in sets:
        s = box_sizes(folder, *size)
        if len(s) < 2:
            print(f"  {name:13s} (no labels found)")
            continue
        deciles = statistics.quantiles(s, n=10)
        print(f"  {name:13s} {len(s):5d} potholes, median {statistics.median(s):5.1f} px "
              f"(middle 80%: {deciles[0]:.0f}-{deciles[-1]:.0f} px)")
    print("  YOLO's finest grid cell is 8 px, so most dashcam potholes are smaller than one cell.")


# Pseudo-labels

def show_pseudo_labels():
    # prints how many pothole pseudo-labels each method produced from the adaptation frames
    heading("Pseudo-labels from the adaptation footage")
    n_frames = len(list((PROJECT_ROOT / "data/frames/adapt").glob("*.jpg")))
    folders = sorted((PROJECT_ROOT / "data/pseudo").glob("model*"))
    if not folders:
        print("  No pseudo-label sets found.")
        return
    print(f"  {n_frames} adaptation frames in total")
    print(f"  {'set':28s} {'positive':>9s} {'boxes':>6s} {'background':>11s} {'left out':>9s}")
    for folder in folders:
        labels = list((folder / "labels").glob("*.txt"))
        positive = [f for f in labels if f.read_text().strip()]
        boxes = sum(len(f.read_text().strip().splitlines()) for f in positive)
        print(f"  {folder.name:28s} {len(positive):9d} {boxes:6d} {len(labels) - len(positive):11d} "
              f"{n_frames - len(labels):9d}")


#  Public test examples 

def public_examples():
    # saves and opens Model 1's predictions next to the true boxes on public test images
    heading("Model 1 on public test images")
    out = DEMO / "public_test_examples"
    if REMAKE or not (out / "val_batch0_pred.jpg").exists():
        print("  Making the example images (about a minute) ...")
        from ultralytics import YOLO
        cfg = yaml.safe_load(CONFIG.read_text())
        YOLO(str(weights("model1"))).val(data=str(PUBLIC_YAML), split="test", imgsz=cfg["imgsz"],
                                          device=cfg["device"], plots=True, verbose=False,
                                          project=str(DEMO), name="public_test_examples", exist_ok=True)
    open_path(out / "val_batch0_labels.jpg")                   # true boxes
    open_path(out / "val_batch0_pred.jpg")                     # model's boxes


# still image

def still_image():
    # runs Model 1 on the zoomed screenshot of the third-party pothole and opens the result
    heading("Same pothole, zoomed in")
    image = first_match(PROJECT_ROOT / "data/other", "pothole_frame*.png")
    if image is None:
        print("  No data/other/pothole_frame*.png found.")
        return
    from ultralytics import YOLO
    cfg = yaml.safe_load(CONFIG.read_text())
    result = YOLO(str(weights("model1"))).predict(str(image), conf=0.25, imgsz=cfg["imgsz"], device=cfg["device"],
                                                  save=True, project=str(DEMO), name="still",
                                                  exist_ok=True, verbose=False)[0]
    for conf in result.boxes.conf.tolist():
        print(f"  Pothole detected, confidence {conf:.2f}")
    if len(result.boxes) == 0:
        print("  No detection.")
    saved = first_match(DEMO / "still", f"{image.stem}.*")      # Ultralytics saves the result as .jpg, whatever the input
    open_path(saved if saved else DEMO / "still")               # fall back to opening the folder


# Videos

def comparison_video(video, extra_args, suffix, force=False, stamp=False):
    # opens the side-by-side video for `video`, making it first with demo_video.py if needed;
    # stamp=True adds the date and time to the name, so earlier videos are kept
    if video is None:
        print("  Video not found.")
        return
    cfg = yaml.safe_load(CONFIG.read_text())
    out = DEMO / f"compare_{video.stem.replace(' ', '-')}_seed{SEED}_{cfg['imgsz']}{suffix}.mp4"
    if force or REMAKE or not out.exists():                    # reuse a finished video, so the live demo is instant
        print("  Making the video (a few minutes) ...")
        subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "demo_video.py"), "--video", str(video),
                        "--seed", str(SEED), "--no-open", *extra_args], check=True)
        if stamp:
            stamped = out.with_name(f"{out.stem}_{datetime.now():%Y%m%d-%H%M%S}.mp4")   # e.g. ..._20261209-061530.mp4
            n = 2
            while stamped.exists():                             # two runs in the same second: add a counter
                stamped = stamped.with_name(f"{stamped.stem.rsplit('_v', 1)[0]}_v{n}.mp4")
                n += 1
            out.rename(stamped)
            out = stamped
            print(f"  Saved as {out.name}")
    open_path(out)


def third_party_full():
    heading("Third-party clip, full frame (pothole too small: missed)")
    comparison_video(first_match(PROJECT_ROOT / "data/other", "third_party_pothole*"), ["--stride", "1"], "")


def third_party_crop():
    heading("Third-party clip, zoomed on the road (pothole detected)")
    comparison_video(first_match(PROJECT_ROOT / "data/other", "third_party_pothole*"),
                     ["--stride", "1", "--crop", CROP], "_crop")


def test_drive():
    # the longest test-split video from drives.csv, first 45 seconds
    heading("My test drive: all three models side by side")
    with open(PROJECT_ROOT / "manifests" / "drives.csv", newline="") as f:
        files = [PROJECT_ROOT / "data/videos" / r["video_file"].strip()
                 for r in csv.DictReader(f) if r["split"].strip() == "test"]
    files = [p for p in files if p.exists()]
    video = max(files, key=lambda p: p.stat().st_size) if files else None   # largest file = longest drive
    comparison_video(video, ["--seconds", "45"], "")


VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv", ".m4v"}


def list_videos():
    # returns every video in data/videos and data/other, with its split from drives.csv
    splits = {}
    drives = PROJECT_ROOT / "manifests" / "drives.csv"
    if drives.exists():
        with open(drives, newline="") as f:
            splits = {r["video_file"].strip(): r["split"].strip() for r in csv.DictReader(f)}
    videos = []
    for folder in ("data/videos", "data/other"):
        for path in sorted((PROJECT_ROOT / folder).glob("*")):
            if path.suffix.lower() in VIDEO_EXTS:
                videos.append((path, splits.get(path.name, "other")))
    return videos


def any_video():
    # lets me pick one of my videos (or drag in any file) and runs all available models on it
    heading("Detect potholes in a video")
    videos = list_videos()
    for i, (path, split) in enumerate(videos, 1):
        print(f"  {i:2d}) [{split:5s}] {path.name}")
    raw = input("  Number from the list, or drag any video file here (Enter = back): ").strip()
    if not raw:
        return
    if raw.isdigit() and 1 <= int(raw) <= len(videos):
        video = videos[int(raw) - 1][0]
    else:
        video = Path(shlex.split(raw)[0]).expanduser()         # handles quotes and "\\ " from drag-and-drop
    if not video.exists():
        print(f"  Not found: {video}")
        return
    zoom = input("  Zoom on the road? (y/N): ").strip().lower() == "y"
    start = input("  Start at second (Enter = beginning): ").strip()
    length = input("  Length in seconds (Enter = whole video): ").strip()
    args = ["--stride", "1"]
    if zoom:
        args += ["--crop", CROP]
    if start:
        args += ["--start", start]
    if length:
        args += ["--seconds", length]
    comparison_video(video, args, "_crop" if zoom else "", force=True, stamp=True)   # always remake, keep old runs


# 10. Browse test images 

TILE = (800, 450)                                               # each image in the grid, 16:9


def draw_tile(image, truth, predictions, title):
    # draws true boxes (green) and predicted boxes with confidence (red) and fits the image in a tile
    h, w = image.shape[:2]
    thick, ring = max(2, w // 400), int(0.03 * w)              # line width; ring radius for tiny boxes
    for xc, yc, bw, bh in truth:                                # labels are fractions of the image
        cv2.rectangle(image, (int((xc - bw / 2) * w), int((yc - bh / 2) * h)),
                      (int((xc + bw / 2) * w), int((yc + bh / 2) * h)), (0, 200, 0), thick)
        if bw * w < 2 * ring:                                   # tiny pothole: circle it so it's visible when shrunk
            cv2.circle(image, (int(xc * w), int(yc * h)), ring, (0, 200, 0), thick)
    for (x1, y1, x2, y2), conf in predictions:                  # predictions are in pixels
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), thick)
        if x2 - x1 < 2 * ring:
            cv2.circle(image, (int((x1 + x2) / 2), int((y1 + y2) / 2)), int(ring * 1.3), (0, 0, 255), thick)
        cv2.putText(image, f"{conf:.2f}", (int(x1), max(20, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, w / 1600), (0, 0, 255), max(2, w // 600))
    scale = min(TILE[0] / w, (TILE[1] - 30) / h)                # shrink without distorting, leave room for the title
    small = cv2.resize(image, (int(w * scale), int(h * scale)))
    tile = np.full((TILE[1], TILE[0], 3), 30, np.uint8)
    y0, x0 = 30 + (TILE[1] - 30 - small.shape[0]) // 2, (TILE[0] - small.shape[1]) // 2
    tile[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    cv2.putText(tile, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return tile


def browse_images(n_images=6):
    # shows random test images with true boxes (green) and one model's predictions (red); repeat for more
    heading("Browse test images: green = true pothole, red = model's detection")
    import random
    from ultralytics import YOLO
    cfg = yaml.safe_load(CONFIG.read_text())
    test_set = input("  Test set: 1) my dashcam  2) public  (Enter = 1): ").strip() or "1"
    image_dir = (PROJECT_ROOT / "data/dashcam_eval/test/images" if test_set == "1"
                 else PROJECT_ROOT / "data/public/dashcam/test/images")
    available = [m for m in MODELS if weights(m).exists()]
    choice = input(f"  Model: {', '.join(f'{i}) {m}' for i, m in enumerate(available, 1))}  (Enter = 1): ").strip() or "1"
    model_name = available[int(choice) - 1] if choice.isdigit() and 1 <= int(choice) <= len(available) else available[0]
    only_potholes = input("  Only images that contain potholes? (Y/n): ").strip().lower() != "n"

    images = []
    for img in sorted(image_dir.glob("*.jpg")):
        label = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")
        truth = [tuple(map(float, line.split()[1:])) for line in
                 (label.read_text().splitlines() if label.exists() else []) if line.strip()]
        if truth or not only_potholes:
            images.append((img, truth))
    if not images:
        print("  No matching images.")
        return

    model = YOLO(str(weights(model_name)))
    rng = random.Random()                                       # a new random sample every time
    batch = 1
    while True:
        sample = rng.sample(images, min(n_images, len(images)))
        tiles = []
        for img, truth in sample:
            result = model.predict(str(img), conf=0.25, imgsz=cfg["imgsz"], device=cfg["device"], verbose=False)[0]
            predictions = list(zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()))
            tiles.append(draw_tile(cv2.imread(str(img)), truth, predictions,
                                   f"{img.name[:40]}  true {len(truth)} / found {len(predictions)}"))
        while len(tiles) % 2:                                   # fill the last row
            tiles.append(np.full((TILE[1], TILE[0], 3), 30, np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        out = DEMO / f"browse_{'dashcam' if test_set == '1' else 'public'}_{model_name}_{batch}.jpg"
        DEMO.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), grid)
        open_path(out)
        if input("  Another set? (Enter = yes, q = back to menu): ").strip().lower() == "q":
            break
        batch += 1


# Prepare everything

def prepare_all():
    # (re)makes every image and video ahead of time with all available models,
    # so the live demo only opens finished files
    heading("Preparing all demo files")
    global open_path, REMAKE
    real_open, open_path = open_path, lambda path: print(f"  ready: {path}")   # don't open while preparing
    REMAKE = True
    try:
        for step in (public_examples, still_image, third_party_full, third_party_crop, test_drive):
            step()
    finally:
        open_path, REMAKE = real_open, False


#Menu

MENU = [
    ("1", "Results table", show_results),
    ("2", "Pothole sizes at the model's input", show_scale_gap),
    ("3", "Pseudo-label counts (Model 2 vs Model 3)", show_pseudo_labels),
    ("4", "Model 1 on public test images (it works)", public_examples),
    ("5", "Same pothole zoomed in (still image)", still_image),
    ("6", "Third-party clip, full frame (missed)", third_party_full),
    ("7", "Third-party clip, zoomed on road (detected)", third_party_crop),
    ("8", "My test drive: all models side by side", test_drive),
    ("9", "Detect potholes in a video (pick from list or drag in)", any_video),
    ("10", "Browse test images: true boxes vs detections", browse_images),
    ("p", "Prepare all images and videos in advance", prepare_all),
    ("q", "Quit", None),
]


def main():
    # shows the menu and runs the chosen option until 'q'
    print("\nPothole Detection from Dashcam Video: demo")
    print("Models available: " + ", ".join(m for m in MODELS if weights(m).exists()))
    while True:
        print()
        for key, label, _ in MENU:
            print(f"  {key}) {label}")
        try:
            choice = input("Choose an option: ").strip().lower()
        except EOFError:                                        # input closed: stop cleanly
            break
        action = {key: fn for key, _, fn in MENU}.get(choice, "invalid")
        if action is None:                                      # 'q'
            break
        if action == "invalid":
            print("  Not an option, try again.")
            continue
        try:
            action()
        except Exception as error:                              # keep the menu alive during the demo
            print(f"  Something went wrong: {error}")


if __name__ == "__main__":
    main()