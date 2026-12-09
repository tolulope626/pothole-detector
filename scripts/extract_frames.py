import argparse                                                 # reads --split and --every
import csv                                                      # reads drives.csv
import sys                                                      # sys.exit() stops with a message
from pathlib import Path                                        # file paths that work on any OS

import cv2                                                      # OpenCV: reads videos, saves frames

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
DRIVES_CSV = PROJECT_ROOT / "manifests" / "drives.csv"          # which split each video belongs to
VIDEOS = PROJECT_ROOT / "data" / "videos"                       # the original dashcam videos
FRAMES = PROJECT_ROOT / "data" / "frames"                       # where the extracted frames go


def videos_for_split(split):
    # returns [(drive_id, video path)] for every video in the given split
    # inputs:
    #   split: which split to look up in drives.csv, e.g. 'val', 'test' or 'adapt'
    with open(DRIVES_CSV, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"].strip() == split]  # only the rows for this split
    if not rows:                                                # no videos listed for this split
        sys.exit(f"No videos with split '{split}' in {DRIVES_CSV}")
    videos = []                                                 # list of (drive id, video path)
    for r in rows:                                              # one row per video
        path = VIDEOS / r["video_file"].strip()                 # full path to the video file
        if not path.exists():                                   # stop early if a listed video is missing
            sys.exit(f"Video not found: {path}")
        videos.append((r["drive_id"].strip(), path))            # keep it
    return videos


def extract(drive_id, video, out_dir, every_seconds):
    # saves one frame every `every_seconds` seconds and returns how many were saved
    # inputs:
    #   drive_id: the drive's label from drives.csv, e.g. 'B2' (goes in the frame names)
    #   video: path to the video file
    #   out_dir: folder to save the frames in
    #   every_seconds: seconds between saved frames (1, or 0.5 for adaptation)
    cap = cv2.VideoCapture(str(video))                          # open the video
    if not cap.isOpened():                                      # file missing or unreadable
        sys.exit(f"Could not open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)                             # frames per second (60 for my dashcam)
    step = max(1, round(fps * every_seconds))                   # e.g. 60 fps x 1 s = every 60th frame
    video_name = video.stem.replace(" ", "-")                   # no spaces in frame names

    saved, index = 0, 0                                         # frames saved, current frame number
    while True:                                                 # read until the video ends
        if index % step == 0:                                   # a frame we want to keep
            ok, frame = cap.read()                              # decode this frame and keep it
            if not ok:                                          # end of the video
                break
            name = f"{drive_id}_{video_name}_f{index:06d}.jpg"  # e.g. B2_20261202154126_1796243081_f000120.jpg
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])  # save as a high-quality JPEG
            saved += 1                                          # count it
        elif not cap.grab():                                    # skip this frame without decoding it
            break
        index += 1                                              # move to the next frame
    cap.release()                                               # close the video
    return saved                                                # number of frames saved


def main():
    # extracts the frames for one split listed in drives.csv
    # read which split to extract and how far apart the saved frames should be
    parser = argparse.ArgumentParser(description="Extract frames for one split.")
    parser.add_argument("--split", required=True, help="split name in drives.csv, e.g. val, test, adapt")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between saved frames (default 1)")
    args = parser.parse_args()

    out_dir = FRAMES / args.split                               # e.g. data/frames/val
    if out_dir.exists() and any(out_dir.iterdir()):             # never mix old and new frames
        sys.exit(f"{out_dir} already has frames. Delete it first to re-extract.")
    out_dir.mkdir(parents=True, exist_ok=True)                  # create the folder

    total = 0                                                   # frames saved across all videos
    for drive_id, video in videos_for_split(args.split):        # every video in this split
        n = extract(drive_id, video, out_dir, args.every)       # extract its frames
        print(f"  {drive_id}  {video.name}: {n} frames")        # progress line per video
        total += n                                              # add to the total
    print(f"\nSaved {total} frames to {out_dir}")


if __name__ == "__main__":                                      # only runs main() when started as a script
    main()