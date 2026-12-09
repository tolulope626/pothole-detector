import argparse                                                 # reads --seed, --tau, --floor from the command line
import csv                                                      # writes detections.csv
import shutil                                                   # copies frame images
import sys                                                      # sys.exit() stops with a message
from pathlib import Path                                        # file paths that work on any OS

import yaml                                                     # reads experiment.yaml, writes data.yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"           # shared settings (imgsz, device)
ADAPT_FRAMES = PROJECT_ROOT / "data" / "frames" / "adapt"       # unlabelled adaptation frames
PUBLIC = PROJECT_ROOT / "data" / "public" / "dashcam"           # public dashcam-style subset


def run_teacher(teacher, frames, floor, cfg):
    # returns {frame path: [(confidence, xc, yc, w, h), ...]} for detections >= floor
    # inputs:
    #   teacher: path to Model 1's best.pt
    #   frames: list of unlabelled adaptation frame paths
    #   floor: lowest confidence to keep (0.1)
    #   cfg: settings from experiment.yaml (imgsz, device)
    from ultralytics import YOLO                                # imported here so --help works without loading it
    model = YOLO(str(teacher))                                  # load Model 1's trained weights (the teacher)
    detections = {}                                             # frame path -> list of detections
    for frame in frames:                                        # one unlabelled frame at a time
        result = model.predict(str(frame), conf=floor, imgsz=cfg["imgsz"],
                               device=cfg["device"], verbose=False)[0]          # one image in, one result out
        boxes = result.boxes                                    # every box the teacher found, with its confidence
        detections[frame] = [(float(c), *map(float, xywhn))                     # xywhn = centre x, centre y, width, height (0-1)
                             for c, xywhn in zip(boxes.conf.tolist(), boxes.xywhn.tolist())]
    return detections


def classify_frame(dets, tau, floor):
    # returns ('positive' | 'background' | 'uncertain', boxes to keep)
    # inputs:
    #   dets: one frame's detections, each (confidence, xc, yc, w, h)
    #   tau: confidence threshold for a pseudo-label (0.5)
    #   floor: below this, a detection is ignored (0.1)
    kept = [d for d in dets if d[0] >= tau]                     # confident detections become pseudo-labels
    if kept:                                                    # at least one confident box: a pothole example
        return "positive", kept
    if not any(d[0] >= floor for d in dets):                    # nothing worth considering: a pothole-free frame
        return "background", []
    return "uncertain", []                                      # only weak detections: unsure, so leave it out


def main():
    # runs the teacher, sorts frames into positive / background / uncertain,
    # and writes the pseudo-labelled dataset for Model 2
    # read the teacher seed and thresholds from the command line
    parser = argparse.ArgumentParser(description="Threshold pseudo-labels for Model 2.")
    parser.add_argument("--seed", type=int, required=True, help="which Model 1 seed is the teacher")
    parser.add_argument("--tau", type=float, required=True, help="confidence threshold for pseudo-labels")
    parser.add_argument("--floor", type=float, default=0.1, help="below this, a detection is ignored")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())                    # shared settings, same as training
    teacher = PROJECT_ROOT / "runs" / "model1" / f"seed{args.seed}" / "weights" / "best.pt"   # Model 1 with the same seed
    out = PROJECT_ROOT / "data" / "pseudo" / f"model2_seed{args.seed}_t{args.tau:.2f}"         # output folder, named by seed and tau
    frames = sorted(ADAPT_FRAMES.glob("*.jpg"))                 # every adaptation frame, in a fixed order
    if not teacher.exists():                                    # Model 1 must be trained first
        sys.exit(f"Teacher not found: {teacher}")
    if not frames:                                              # frames must be extracted first
        sys.exit(f"No frames in {ADAPT_FRAMES}. Run extract_frames.py --split adapt first.")
    if out.exists():                                            # never overwrite an earlier pseudo-label set
        sys.exit(f"{out} already exists. Delete it first to redo it.")

    print(f"Teacher {teacher.relative_to(PROJECT_ROOT)} on {len(frames)} frames ...")
    detections = run_teacher(teacher, frames, args.floor, cfg)  # step 1: the teacher labels every frame

    (out / "images").mkdir(parents=True)                        # YOLO layout: images/ and labels/ side by side
    (out / "labels").mkdir()
    counts = {"positive": 0, "background": 0, "uncertain": 0}   # how many frames fall in each category
    n_boxes = 0                                                 # total pseudo-label boxes kept
    for frame, dets in detections.items():                      # step 2: decide what to do with each frame
        kind, kept = classify_frame(dets, args.tau, args.floor)
        counts[kind] += 1
        if kind == "uncertain":                                 # uncertain frames are not used for training
            continue
        shutil.copy2(frame, out / "images" / frame.name)        # positive and background frames join the dataset
        lines = [f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for _, xc, yc, w, h in kept]   # YOLO label lines, class 0
        (out / "labels" / f"{frame.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))   # empty file for background
        n_boxes += len(kept)

    with open(out / "detections.csv", "w", newline="") as f:   # keep every raw detection for later analysis
        writer = csv.writer(f)
        writer.writerow(["frame", "confidence", "xc", "yc", "w", "h"])   # header row
        for frame, dets in detections.items():
            for d in dets:                                      # one row per detection
                writer.writerow([frame.name, *(f"{v:.6f}" for v in d)])

    # train on public train + pseudo-labelled frames; validate on the same public set as Model 1
    data = {
        "path": str(out),
        "train": [str(PUBLIC / "train" / "images"), str(out / "images")],   # two folders: public + pseudo-labelled
        "val": str(PUBLIC / "valid" / "images"),                # same validation as Model 1, for a fair comparison
        "names": {0: "Pothole"},                                # one class
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))   # train.py reads this file

    print(f"\ntau = {args.tau}, floor = {args.floor}")          # summary of what was kept
    print(f"  positive frames:   {counts['positive']}  ({n_boxes} pseudo-label boxes)")
    print(f"  background frames: {counts['background']}")
    print(f"  uncertain (left out): {counts['uncertain']}")
    print(f"\nWrote {out}")
    print(f"Train with:  python scripts/train.py --data {out.relative_to(PROJECT_ROOT)}/data.yaml "
          f"--model-name model2 --seed {args.seed}")           # the next command to run


if __name__ == "__main__":                                      # only runs main() when started as a script
    main()