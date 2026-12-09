import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
PANEL = (960, 540)                                              # each panel is a quarter of a 1920x1080 frame
NAMES = {"model1": "Model 1: public only",
         "model2": "Model 2: threshold pseudo-labels",
         "model3": "Model 3: temporal pseudo-labels"}


def load_models(models, seed):
    # returns [(model name, YOLO model)] for every model whose run exists; missing ones are skipped
    from ultralytics import YOLO
    loaded = []
    for name in models:
        weights = PROJECT_ROOT / "runs" / name / f"seed{seed}" / "weights" / "best.pt"
        if weights.exists():
            loaded.append((name, YOLO(str(weights))))
        else:
            print(f"  skipping {name}: {weights.relative_to(PROJECT_ROOT)} not found")
    if not loaded:
        sys.exit("No trained models found.")
    return loaded


def label_panel(image, title, subtitle=""):
    # shrinks a frame to panel size and writes a title bar across the top
    panel = cv2.resize(image, PANEL)
    cv2.rectangle(panel, (0, 0), (PANEL[0], 44), (0, 0, 0), -1)                # black bar for the title
    cv2.putText(panel, title, (12, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    if subtitle:
        cv2.putText(panel, subtitle, (PANEL[0] - 230, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return panel


def grid(panels):
    # arranges up to 4 panels in a 2x2 grid (empty spots stay black)
    blank = np.zeros((PANEL[1], PANEL[0], 3), np.uint8)
    panels = panels + [blank] * (4 - len(panels))
    return np.vstack([np.hstack(panels[0:2]), np.hstack(panels[2:4])])


def open_writer(path, fps):
    # opens an MP4 writer, trying H.264 first (plays everywhere) and falling back to MPEG-4
    size = (PANEL[0] * 2, PANEL[1] * 2)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
    sys.exit("Could not open a video writer for MP4.")


def crop(frame, box):
    # cuts out part of the frame (x0,y0,x1,y1 as fractions of width and height); no box = whole frame
    if not box:
        return frame
    x0, y0, x1, y1 = map(float, box.split(","))
    h, w = frame.shape[:2]
    return frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def open_video(path):
    # opens the finished video in the default player (macOS: QuickTime, or whatever plays .mp4)
    if sys.platform == "darwin":                                # "darwin" = macOS
        subprocess.run(["open", str(path)])
    elif sys.platform.startswith("win"):
        os.startfile(str(path))
    else:                                                       # Linux
        subprocess.run(["xdg-open", str(path)])


def main():
    # runs every model with ByteTrack on the same video and writes one 2x2 comparison video:
    # original | Model 1
    # Model 2  | Model 3
    parser = argparse.ArgumentParser(description="Side-by-side demo video of the three models.")
    parser.add_argument("--video", required=True, help="path to the video to run on")
    parser.add_argument("--seed", type=int, default=0, help="which seed of each model to show")
    parser.add_argument("--models", nargs="+", default=["model1", "model2", "model3"])
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence to draw a box")
    parser.add_argument("--start", type=float, default=0, help="start time in seconds")
    parser.add_argument("--seconds", type=float, default=None, help="length to process (default: whole video)")
    parser.add_argument("--stride", type=int, default=2, help="use every Nth frame (2 = half the frames, faster)")
    parser.add_argument("--no-open", action="store_true", help="don't open the video when finished")
    parser.add_argument("--imgsz", type=int, default=None, help="model input size (default: from the config, 640)")
    parser.add_argument("--crop", default=None, help="zoom into part of the frame: x0,y0,x1,y1 as fractions, e.g. 0.2,0.3,0.9,0.9")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    imgsz = args.imgsz or cfg["imgsz"]                          # larger input = small potholes stay visible, but slower
    video = (PROJECT_ROOT / args.video).resolve() if not Path(args.video).is_absolute() else Path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    first = int(args.start * fps)                               # first frame to process
    last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if args.seconds is None else first + int(args.seconds * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)                     # jump to the start time

    models = load_models(args.models, args.seed)
    out_dir = PROJECT_ROOT / "runs" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"compare_{video.stem.replace(' ', '-')}_seed{args.seed}_{imgsz}{'_crop' if args.crop else ''}.mp4"
    writer, codec = open_writer(out_path, fps / args.stride)    # output plays at real-time speed

    print(f"Processing frames {first}-{last} of {video.name} with {[n for n, _ in models]} ...")
    index = first
    while index < last:
        ok, frame = cap.read()
        if not ok:                                              # end of the video
            break
        if (index - first) % args.stride == 0:
            frame = crop(frame, args.crop)                      # same zoom for the original and every model
            panels = [label_panel(frame, "Original")]
            for name, model in models:
                result = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=args.conf,
                                     imgsz=imgsz, device=cfg["device"], verbose=False)[0]   # persist = keep tracks between frames
                n = len(result.boxes)
                panels.append(label_panel(result.plot(), NAMES.get(name, name), f"{n} detection{'s' * (n != 1)}"))
            writer.write(grid(panels))
        index += 1
    writer.release()
    cap.release()
    print(f"Wrote {out_path} ({codec})")

    if not args.no_open:
        open_video(out_path)


if __name__ == "__main__":
    main()