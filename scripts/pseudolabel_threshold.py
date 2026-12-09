import argparse
import csv
import shutil
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
ADAPT_FRAMES = PROJECT_ROOT / "data" / "frames" / "adapt"
PUBLIC = PROJECT_ROOT / "data" / "public" / "dashcam"


def run_teacher(teacher, frames, floor, cfg):
    # Return {frame path: [(confidence, xc, yc, w, h), ...]} for detections >= floor.
    from ultralytics import YOLO
    model = YOLO(str(teacher))
    detections = {}
    for frame in frames:
        result = model.predict(str(frame), conf=floor, imgsz=cfg["imgsz"],
                               device=cfg["device"], verbose=False)[0]
        boxes = result.boxes
        detections[frame] = [(float(c), *map(float, xywhn))
                             for c, xywhn in zip(boxes.conf.tolist(), boxes.xywhn.tolist())]
    return detections


def classify_frame(dets, tau, floor):
    # Return ('positive' | 'background' | 'uncertain', boxes to keep).
    kept = [d for d in dets if d[0] >= tau]
    if kept:
        return "positive", kept
    if not any(d[0] >= floor for d in dets):
        return "background", []
    return "uncertain", []


def main():
    parser = argparse.ArgumentParser(description="Threshold pseudo-labels for Model 2.")
    parser.add_argument("--seed", type=int, required=True, help="which Model 1 seed is the teacher")
    parser.add_argument("--tau", type=float, required=True, help="confidence threshold for pseudo-labels")
    parser.add_argument("--floor", type=float, default=0.1, help="below this, a detection is ignored")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    teacher = PROJECT_ROOT / "runs" / "model1" / f"seed{args.seed}" / "weights" / "best.pt"
    out = PROJECT_ROOT / "data" / "pseudo" / f"model2_seed{args.seed}_t{args.tau:.2f}"
    frames = sorted(ADAPT_FRAMES.glob("*.jpg"))
    if not teacher.exists():
        sys.exit(f"Teacher not found: {teacher}")
    if not frames:
        sys.exit(f"No frames in {ADAPT_FRAMES}. Run extract_frames.py --split adapt first.")
    if out.exists():
        sys.exit(f"{out} already exists. Delete it first to redo it.")

    print(f"Teacher {teacher.relative_to(PROJECT_ROOT)} on {len(frames)} frames ...")
    detections = run_teacher(teacher, frames, args.floor, cfg)

    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir()
    counts = {"positive": 0, "background": 0, "uncertain": 0}
    n_boxes = 0
    for frame, dets in detections.items():
        kind, kept = classify_frame(dets, args.tau, args.floor)
        counts[kind] += 1
        if kind == "uncertain":
            continue
        shutil.copy2(frame, out / "images" / frame.name)
        lines = [f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for _, xc, yc, w, h in kept]
        (out / "labels" / f"{frame.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_boxes += len(kept)

    with open(out / "detections.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "confidence", "xc", "yc", "w", "h"])
        for frame, dets in detections.items():
            for d in dets:
                writer.writerow([frame.name, *(f"{v:.6f}" for v in d)])

    data = {
        "path": str(out),
        "train": [str(PUBLIC / "train" / "images"), str(out / "images")],
        "val": str(PUBLIC / "valid" / "images"),
        "names": {0: "Pothole"},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    print(f"\ntau = {args.tau}, floor = {args.floor}")
    print(f"  positive frames:   {counts['positive']}  ({n_boxes} pseudo-label boxes)")
    print(f"  background frames: {counts['background']}")
    print(f"  uncertain (left out): {counts['uncertain']}")
    print(f"\nWrote {out}")
    print(f"Train with:  python scripts/train.py --data {out.relative_to(PROJECT_ROOT)}/data.yaml "
          f"--model-name model2 --seed {args.seed}")


if __name__ == "__main__":
    main()