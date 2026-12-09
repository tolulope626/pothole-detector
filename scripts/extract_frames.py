import argparse
import csv
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
DRIVES_CSV = PROJECT_ROOT / "manifests" / "drives.csv"          # which split each video belongs to
VIDEOS = PROJECT_ROOT / "data" / "videos"
FRAMES = PROJECT_ROOT / "data" / "frames"


def videos_for_split(split):
    # returns [(drive_id, video path)] for every video in the given split
    with open(DRIVES_CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"].strip() == split]
    if not rows:
        sys.exit(f"No videos with split '{split}' in {DRIVES_CSV}")
    videos = []
    for r in rows:
        path = VIDEOS / r["video_file"].strip()
        if not path.exists():                                   # stop early if a listed video is missing
            sys.exit(f"Video not found: {path}")
        videos.append((r["drive_id"].strip(), path))
    return videos


def extract(drive_id, video, out_dir, every_seconds):
    # saves one frame every `every_seconds` seconds and returns how many were saved
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(fps * every_seconds))    # e.g. 60 fps x 1 s = every 60th frame
    video_name = video.stem.replace(" ", "-")    # no spaces in frame names

    saved, index = 0, 0
    while True:
        if index % step == 0:
            ok, frame = cap.read()               # decode this frame and keep it
            if not ok:                           # end of the video
                break
            name = f"{drive_id}_{video_name}_f{index:06d}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        elif not cap.grab():                     # skip this frame without decoding it
            break
        index += 1
    cap.release()
    return saved


def main():
    # extracts the frames for one split listed in drives.csv
    # read which split to extract and how far apart the saved frames should be
    parser = argparse.ArgumentParser(description="Extract frames for one split.")
    parser.add_argument("--split", required=True, help="split name in drives.csv, e.g. val, test, adapt")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between saved frames (default 1)")
    args = parser.parse_args()

    out_dir = FRAMES / args.split
    if out_dir.exists() and any(out_dir.iterdir()):             # never mix old and new frames
        sys.exit(f"{out_dir} already has frames. Delete it first to re-extract.")
    out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for drive_id, video in videos_for_split(args.split):
        n = extract(drive_id, video, out_dir, args.every)
        print(f"  {drive_id}  {video.name}: {n} frames")
        total += n
    print(f"\nSaved {total} frames to {out_dir}")


if __name__ == "__main__":
    main()