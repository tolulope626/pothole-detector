import argparse                                                 # reads --seed, --tau, --window, --floor
import csv                                                      # reads drives.csv, writes detections.csv
import shutil                                                   # copies frame images
import sys                                                      # sys.exit() stops with a message
from collections import defaultdict                             # dict that creates missing keys automatically
from pathlib import Path                                        # file paths that work on any OS

import yaml                                                     # reads/writes the YAML config files

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"           # shared settings (imgsz, device)
DRIVES_CSV = PROJECT_ROOT / "manifests" / "drives.csv"          # which video belongs to which split
VIDEOS = PROJECT_ROOT / "data" / "videos"                       # the original dashcam videos
ADAPT_FRAMES = PROJECT_ROOT / "data" / "frames" / "adapt"       # the same frames Model 2 labels
PUBLIC = PROJECT_ROOT / "data" / "public" / "dashcam"           # public dashcam-style subset


def adapt_videos():
    # returns [(drive_id, video path)] for every adaptation video in drives.csv
    # inputs:
    #   none: reads manifests/drives.csv
    with open(DRIVES_CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"].strip() == "adapt"]   # only the unlabelled adaptation drives
    return [(r["drive_id"].strip(), VIDEOS / r["video_file"].strip()) for r in rows]


def write_tracker_config(path, floor):
    # copies Ultralytics' ByteTrack settings, lowering its thresholds to our floor so
    # weak detections are tracked instead of being dropped before smoothing
    # inputs:
    #   path: where to save the new ByteTrack settings file
    #   floor: the lowest confidence ByteTrack should still track (0.1)
    import ultralytics
    default = Path(ultralytics.__file__).parent / "cfg" / "trackers" / "bytetrack.yaml"   # the default settings file
    settings = yaml.safe_load(default.read_text())
    settings["track_high_thresh"] = floor                       # first matching round uses detections >= floor
    settings["new_track_thresh"] = floor                        # a detection >= floor may start a new track
    settings["track_low_thresh"] = min(settings.get("track_low_thresh", 0.1), floor / 2)   # second round, even weaker
    path.write_text(yaml.safe_dump(settings, sort_keys=False))  # saved next to the output, as a record


def track_video(teacher, video, tracker_cfg, floor, cfg):
    # runs the teacher with ByteTrack on every frame of a video and returns
    # {frame index: [(track id, confidence, xc, yc, w, h), ...]}
    # inputs:
    #   teacher: path to Model 1's best.pt
    #   video: path to one adaptation video
    #   tracker_cfg: path to the lowered ByteTrack settings
    #   floor: lowest confidence to keep (0.1)
    #   cfg: settings from experiment.yaml (imgsz, device)
    from ultralytics import YOLO
    model = YOLO(str(teacher))                                  # a fresh model per video, so tracks never carry over
    per_frame = {}                                              # frame index -> detections in that frame
    results = model.track(source=str(video), stream=True, conf=floor, imgsz=cfg["imgsz"],
                          device=cfg["device"], tracker=str(tracker_cfg), verbose=False)   # detect + track, frame by frame
    for index, result in enumerate(results):                   # one result per video frame, in order
        boxes = result.boxes
        ids = boxes.id.tolist() if boxes.id is not None else [-1] * len(boxes.conf)   # -1 = not in a track
        per_frame[index] = [(int(t), float(c), *map(float, b))  # (track id, confidence, box)
                            for t, c, b in zip(ids, boxes.conf.tolist(), boxes.xywhn.tolist())]
    return per_frame


def smooth(per_frame, window):
    # returns {frame index: [(track id, confidence, smoothed confidence, xc, yc, w, h), ...]};
    # smoothed confidence = the track's average confidence over the `window` frames centred on
    # this one, with frames where the track was not detected counting as 0
    # inputs:
    #   per_frame: {frame index: [(track id, confidence, xc, yc, w, h), ...]} from track_video()
    #   window: number of frames to average over (15)
    track_conf = defaultdict(dict)                              # track id -> {frame index: confidence}
    for index, dets in per_frame.items():                       # pass 1: collect each track's confidence history
        for track_id, conf, *_ in dets:
            if track_id != -1:                                  # untracked boxes have no history
                track_conf[track_id][index] = conf

    half = window // 2                                          # 15 frames -> 7 before, this one, 7 after
    smoothed = {}
    for index, dets in per_frame.items():                       # pass 2: smooth every detection
        rows = []
        for track_id, conf, *box in dets:
            if track_id == -1:                                  # not in a track: nothing to smooth over
                s = conf
            else:
                confs = track_conf[track_id]                    # this track's confidences
                s = sum(confs.get(i, 0.0) for i in range(index - half, index + half + 1)) / (2 * half + 1)   # missing frames count as 0
            rows.append((track_id, conf, s, *box))              # keep raw and smoothed side by side
        smoothed[index] = rows
    return smoothed


def classify_frame(dets, tau, floor):
    # same rule as Model 2, but deciding with the smoothed confidence
    # inputs:
    #   dets: one frame's detections, each (track id, confidence, smoothed confidence, xc, yc, w, h)
    #   tau: threshold on the smoothed confidence (0.5)
    #   floor: below this raw confidence, a detection is ignored (0.1)
    kept = [d for d in dets if d[2] >= tau]                     # d[2] = smoothed confidence
    if kept:                                                    # a steady, confident track: a pothole example
        return "positive", kept
    if not any(d[1] >= floor for d in dets):                    # d[1] = raw confidence
        return "background", []
    return "uncertain", []                                      # weak or flickering detections: leave it out


def main():
    # tracks every adaptation video, smooths confidence along each track, sorts the
    # adaptation frames into positive / background / uncertain, and writes Model 3's dataset
    parser = argparse.ArgumentParser(description="Temporal-smoothed pseudo-labels for Model 3.")
    parser.add_argument("--seed", type=int, required=True, help="which Model 1 seed is the teacher")
    parser.add_argument("--tau", type=float, required=True, help="threshold on the smoothed confidence")
    parser.add_argument("--window", type=int, default=15, help="smoothing window in video frames (odd number)")
    parser.add_argument("--floor", type=float, default=0.1, help="below this, a detection is ignored")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())                    # shared settings, same as training
    teacher = PROJECT_ROOT / "runs" / "model1" / f"seed{args.seed}" / "weights" / "best.pt"   # Model 1 with the same seed
    out = PROJECT_ROOT / "data" / "pseudo" / f"model3_seed{args.seed}_t{args.tau:.2f}_w{args.window}"   # named by seed, tau, window
    frames = sorted(ADAPT_FRAMES.glob("*.jpg"))                 # the frames to label (same as Model 2)
    if not teacher.exists():                                    # Model 1 must be trained first
        sys.exit(f"Teacher not found: {teacher}")
    if not frames:                                              # frames must be extracted first
        sys.exit(f"No frames in {ADAPT_FRAMES}. Run extract_frames.py --split adapt first.")
    if out.exists():                                            # never overwrite an earlier pseudo-label set
        sys.exit(f"{out} already exists. Delete it first to redo it.")
    out.mkdir(parents=True)
    tracker_cfg = out / "bytetrack_low.yaml"                    # our lowered ByteTrack settings
    write_tracker_config(tracker_cfg, args.floor)

    # track every adaptation video at full frame rate and smooth along each track
    smoothed = {}                                               # (drive id, video name) -> {frame index: rows}
    for drive_id, video in adapt_videos():
        print(f"Tracking {video.name} ...")
        per_frame = track_video(teacher, video, tracker_cfg, args.floor, cfg)   # step 1: detect + track
        smoothed[(drive_id, video.stem.replace(" ", "-"))] = smooth(per_frame, args.window)   # step 2: smooth

    # label exactly the frames Model 2 uses; their names say which video and frame they are
    (out / "images").mkdir()                                    # YOLO layout: images/ and labels/
    (out / "labels").mkdir()
    counts = {"positive": 0, "background": 0, "uncertain": 0}   # how many frames fall in each category
    n_boxes = 0                                                 # total pseudo-label boxes kept
    csv_rows = []                                               # every detection, for detections.csv
    for frame in frames:
        drive_id, rest = frame.stem.split("_", 1)               # e.g. "B2", "20261202154126_1796243081-2_f000120"
        video_name, index = rest.rsplit("_f", 1)                # video name and frame number
        dets = smoothed[(drive_id, video_name)].get(int(index), [])   # this frame's smoothed detections
        kind, kept = classify_frame(dets, args.tau, args.floor) # step 3: decide what to do with the frame
        counts[kind] += 1
        csv_rows += [[frame.name, *d] for d in dets]
        if kind == "uncertain":                                 # uncertain frames are not used for training
            continue
        shutil.copy2(frame, out / "images" / frame.name)        # positive and background frames join the dataset
        lines = [f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for _, _, _, xc, yc, w, h in kept]   # YOLO label lines, class 0
        (out / "labels" / f"{frame.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))   # empty file for background
        n_boxes += len(kept)

    with open(out / "detections.csv", "w", newline="") as f:   # every detection on the labelled frames
        writer = csv.writer(f)
        writer.writerow(["frame", "track_id", "confidence", "smoothed", "xc", "yc", "w", "h"])   # header row
        writer.writerows(csv_rows)

    # train on public train + pseudo-labelled frames; validate on the same public set as Model 1
    data = {
        "path": str(out),
        "train": [str(PUBLIC / "train" / "images"), str(out / "images")],   # two folders: public + pseudo-labelled
        "val": str(PUBLIC / "valid" / "images"),                # same validation as Models 1 and 2
        "names": {0: "Pothole"},                                # one class
    }
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))   # train.py reads this file

    print(f"\ntau = {args.tau}, window = {args.window} frames, floor = {args.floor}")   # summary of what was kept
    print(f"  positive frames:   {counts['positive']}  ({n_boxes} pseudo-label boxes)")
    print(f"  background frames: {counts['background']}")
    print(f"  uncertain (left out): {counts['uncertain']}")
    print(f"\nWrote {out}")
    print(f"Train with:  python scripts/train.py --data {out.relative_to(PROJECT_ROOT)}/data.yaml "
          f"--model-name model3 --seed {args.seed}")           # the next command to run


if __name__ == "__main__":                                      # only runs main() when started as a script
    main()