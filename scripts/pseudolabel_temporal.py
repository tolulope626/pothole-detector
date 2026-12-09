import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
DRIVES_CSV = PROJECT_ROOT / "manifests" / "drives.csv"
VIDEOS = PROJECT_ROOT / "data" / "videos"
ADAPT_FRAMES = PROJECT_ROOT / "data" / "frames" / "adapt"       # the same frames Model 2 labels
PUBLIC = PROJECT_ROOT / "data" / "public" / "dashcam"


def adapt_videos():
    # returns [(drive_id, video path)] for every adaptation video in drives.csv
    with open(DRIVES_CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"].strip() == "adapt"]
    return [(r["drive_id"].strip(), VIDEOS / r["video_file"].strip()) for r in rows]


def write_tracker_config(path, floor):
    # copies Ultralytics' ByteTrack settings, lowering its thresholds to our floor so
    # weak detections are tracked instead of being dropped before smoothing
    import ultralytics
    default = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"
    settings = yaml.safe_load(default.read_text())
    settings["track_high_thresh"] = floor                       # first matching round uses detections >= floor
    settings["new_track_thresh"] = floor                        # a detection >= floor may start a new track
    settings["track_low_thresh"] = min(settings.get("track_low_thresh", 0.1), floor / 2)   # second round, even weaker
    path.write_text(yaml.safe_dump(settings, sort_keys=False))


def track_video(teacher, video, tracker_cfg, floor, cfg):
    # runs the teacher with ByteTrack on every frame of a video and returns
    # {frame index: [(track id, confidence, xc, yc, w, h), ...]}
    from ultralytics import YOLO
    model = YOLO(str(teacher))                                  # a fresh model per video, so tracks never carry over
    per_frame = {}
    results = model.track(source=str(video), stream=True, conf=floor, imgsz=cfg["imgsz"],
                          device=cfg["device"], tracker=str(tracker_cfg), verbose=False)
    for index, result in enumerate(results):                   # one result per video frame, in order
        boxes = result.boxes
        ids = boxes.id.tolist() if boxes.id is not None else [-1] * len(boxes.conf)   # -1 = not in a track
        per_frame[index] = [(int(t), float(c), *map(float, b))
                            for t, c, b in zip(ids, boxes.conf.tolist(), boxes.xywhn.tolist())]
    return per_frame


def smooth(per_frame, window):
    # returns {frame index: [(track id, confidence, smoothed confidence, xc, yc, w, h), ...]};
    # smoothed confidence = the track's average confidence over the `window` frames centred on
    # this one, with frames where the track was not detected counting as 0
    track_conf = defaultdict(dict)                              # track id -> {frame index: confidence}
    for index, dets in per_frame.items():
        for track_id, conf, *_ in dets:
            if track_id != -1:
                track_conf[track_id][index] = conf

    half = window // 2
    smoothed = {}
    for index, dets in per_frame.items():
        rows = []
        for track_id, conf, *box in dets:
            if track_id == -1:                                  # not in a track: nothing to smooth over
                s = conf
            else:
                confs = track_conf[track_id]
                s = sum(confs.get(i, 0.0) for i in range(index - half, index + half + 1)) / (2 * half + 1)
            rows.append((track_id, conf, s, *box))
        smoothed[index] = rows
    return smoothed


def classify_frame(dets, tau, floor):
    # same rule as Model 2, but deciding with the smoothed confidence
    kept = [d for d in dets if d[2] >= tau]                     # d[2] = smoothed confidence
    if kept:
        return "positive", kept
    if not any(d[1] >= floor for d in dets):                    # d[1] = raw confidence
        return "background", []
    return "uncertain", []


def main():
    # tracks every adaptation video, smooths confidence along each track, sorts the
    # adaptation frames into positive / background / uncertain, and writes Model 3's dataset
    parser = argparse.ArgumentParser(description="Temporal-smoothed pseudo-labels for Model 3.")
    parser.add_argument("--seed", type=int, required=True, help="which Model 1 seed is the teacher")
    parser.add_argument("--tau", type=float, required=True, help="threshold on the smoothed confidence")
    parser.add_argument("--window", type=int, default=15, help="smoothing window in video frames (odd number)")
    parser.add_argument("--floor", type=float, default=0.1, help="below this, a detection is ignored")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    teacher = PROJECT_ROOT / "runs" / "model1" / f"seed{args.seed}" / "weights" / "best.pt"
    out = PROJECT_ROOT / "data" / "pseudo" / f"model3_seed{args.seed}_t{args.tau:.2f}_w{args.window}"
    frames = sorted(ADAPT_FRAMES.glob("*.jpg"))
    if not teacher.exists():
        sys.exit(f"Teacher not found: {teacher}")
    if not frames:
        sys.exit(f"No frames in {ADAPT_FRAMES}. Run extract_frames.py --split adapt first.")
    if out.exists():                                            # never overwrite an earlier pseudo-label set
        sys.exit(f"{out} already exists. Delete it first to redo it.")
    out.mkdir(parents=True)
    tracker_cfg = out / "bytetrack_low.yaml"
    write_tracker_config(tracker_cfg, args.floor)

    # track every adaptation video at full frame rate and smooth along each track
    smoothed = {}                                               # (drive id, video name) -> {frame index: rows}
    for drive_id, video in adapt_videos():
        print(f"Tracking {video.name} ...")
        per_frame = track_video(teacher, video, tracker_cfg, args.floor, cfg)
        smoothed[(drive_id, video.stem.replace(" ", "-"))] = smooth(per_frame, args.window)

    # label exactly the frames Model 2 uses; their names say which video and frame they are
    (out / "images").mkdir()
    (out / "labels").mkdir()
    counts = {"positive": 0, "background": 0, "uncertain": 0}
    n_boxes = 0
    csv_rows = []
    for frame in frames:
        drive_id, rest = frame.stem.split("_", 1)               # e.g. "B2", "20261202154126_1796243081-2_f000120"
        video_name, index = rest.rsplit("_f", 1)
        dets = smoothed[(drive_id, video_name)].get(int(index), [])
        kind, kept = classify_frame(dets, args.tau, args.floor)
        counts[kind] += 1
        csv_rows += [[frame.name, *d] for d in dets]
        if kind == "uncertain":                                 # uncertain frames are not used for training
            continue
        shutil.copy2(frame, out / "images" / frame.name)
        lines = [f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for _, _, _, xc, yc, w, h in kept]
        (out / "labels" / f"{frame.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_boxes += len(kept)

    with open(out / "detections.csv", "w", newline="") as f:   # every detection on the labelled frames
        writer = csv.writer(f)
        writer.writerow(["frame", "track_id", "confidence", "smoothed", "xc", "yc", "w", "h"])
        writer.writerows(csv_rows)

    # train on public train + pseudo-labelled frames; validate on the same public set as Model 1
    data = {
        "path": str(out),
        "train": [str(PUBLIC / "train" / "images"), str(out / "images")],
        "val": str(PUBLIC / "valid" / "images"),
        "names": {0: "Pothole"},
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    print(f"\ntau = {args.tau}, window = {args.window} frames, floor = {args.floor}")
    print(f"  positive frames:   {counts['positive']}  ({n_boxes} pseudo-label boxes)")
    print(f"  background frames: {counts['background']}")
    print(f"  uncertain (left out): {counts['uncertain']}")
    print(f"\nWrote {out}")
    print(f"Train with:  python scripts/train.py --data {out.relative_to(PROJECT_ROOT)}/data.yaml "
          f"--model-name model3 --seed {args.seed}")


if __name__ == "__main__":
    main()