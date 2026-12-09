import csv
import re
import sys
import zipfile
from pathlib import Path

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
ANNOTATIONS = PROJECT_ROOT / "data" / "annotations"             # CVAT exports
DRIVES_CSV = PROJECT_ROOT / "manifests" / "drives.csv"
VIDEOS = PROJECT_ROOT / "data" / "videos"
OUT = PROJECT_ROOT / "data" / "dashcam_eval"
SPLITS = ["val", "test"]
ZIP_NAME = re.compile(r"^(val|test)_(.+)_cvat\.zip$")   # e.g. test_0186-2_cvat.zip


def find_video(video_id):
    # returns (drive_id, split, video path) for the video whose name ends with video_id
    with open(DRIVES_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    matches = [r for r in rows
               if Path(r["video_file"].strip()).stem.replace(" ", "-").endswith(video_id)]  # spaces -> dashes, as in zip names
    if len(matches) != 1:                                       # the id must point to exactly one video
        sys.exit(f"Expected one video ending in '{video_id}' in {DRIVES_CSV}, found {len(matches)}")
    r = matches[0]
    return r["drive_id"].strip(), r["split"].strip(), VIDEOS / r["video_file"].strip()


def read_cvat_zip(zip_path):
    # returns (all frame numbers in the task, {frame number: label text})
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        frames = set()
        for list_file in (n for n in names if n.endswith(".txt") and "/" not in n):   # top-level list of every frame in the task
            for line in zf.read(list_file).decode().splitlines():
                m = re.search(r"frame_(\d+)", line)
                if m:
                    frames.add(int(m[1]))
        labels = {}
        for n in names:                                         # one label file per frame that has boxes
            m = re.search(r"^labels/.*frame_(\d+)\.txt$", n)
            if m:
                labels[int(m[1])] = zf.read(n).decode()
    if not frames:
        sys.exit(f"{zip_path.name}: no frame list found (expected a <subset>.txt file in the zip)")
    if not set(labels) <= frames:                               # every labelled frame must be in the task
        sys.exit(f"{zip_path.name}: some label files are not in the frame list")
    for frame, text in labels.items():                          # every box must be class 0 with 5 values
        for line in text.splitlines():
            parts = line.split()
            if parts and (len(parts) != 5 or parts[0] != "0"):
                sys.exit(f"{zip_path.name} frame {frame}: unexpected label line '{line}'")
    return frames, labels


def cut_frames(video, frame_numbers, out_dir, prefix):
    # saves the given frame numbers of a video as JPEGs and returns {frame number: image name}
    cap = cv2.VideoCapture(str(video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max(frame_numbers) >= n_frames:                          # a frame past the end means the export doesn't match the video
        sys.exit(f"{video.name}: frame {max(frame_numbers)} requested but the video has {n_frames}")
    wanted = set(frame_numbers)
    saved = {}
    for index in range(max(wanted) + 1):                        # walk through the video once
        if index in wanted:
            ok, image = cap.read()                              # decode and keep this frame
            if not ok:
                sys.exit(f"{video.name}: could not read frame {index}")
            name = f"{prefix}_f{index:06d}.jpg"
            cv2.imwrite(str(out_dir / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved[index] = name
        elif not cap.grab():                                    # skip this frame without decoding it
            sys.exit(f"{video.name}: video ended early at frame {index}")
    cap.release()
    return saved


def main():
    # converts every CVAT export into frames + label files and writes data.yaml
    if OUT.exists():                                            # never overwrite a finished build
        sys.exit(f"{OUT} already exists. To rebuild, delete it first:  rm -rf data/dashcam_eval")
    zips = sorted(p for p in ANNOTATIONS.glob("*_cvat.zip") if ZIP_NAME.match(p.name))
    if not zips:
        sys.exit(f"No <split>_<id>_cvat.zip files in {ANNOTATIONS}")

    for s in SPLITS:
        (OUT / s / "images").mkdir(parents=True)
        (OUT / s / "labels").mkdir(parents=True)

    totals = {s: [0, 0, 0] for s in SPLITS}   # frames, frames with potholes, boxes
    for zip_path in zips:
        split, video_id = ZIP_NAME.match(zip_path.name).groups()        # e.g. ('test', '0186-2')
        drive_id, csv_split, video = find_video(video_id)
        if csv_split != split:                                  # the zip name and drives.csv must agree
            sys.exit(f"{zip_path.name} says '{split}' but drives.csv puts {video.name} in '{csv_split}'")

        frames, labels = read_cvat_zip(zip_path)
        prefix = f"{drive_id}_{video.stem.replace(' ', '-')}"   # e.g. C_20261207110554_1796660186-2
        saved = cut_frames(video, frames, OUT / split / "images", prefix)
        boxes = 0
        for frame, image_name in saved.items():                 # write a label file for every frame
            text = labels.get(frame, "")                        # no label file in the zip = no pothole
            (OUT / split / "labels" / image_name.replace(".jpg", ".txt")).write_text(text)
            boxes += sum(1 for line in text.splitlines() if line.strip())

        positives = sum(1 for f in saved if labels.get(f, "").strip())   # frames with at least one box
        print(f"  {split:4s} {drive_id:3s} {video.name}: {len(saved)} frames, "
              f"{positives} with potholes, {boxes} boxes")
        totals[split] = [a + b for a, b in zip(totals[split], [len(saved), positives, boxes])]

    # Ultralytics needs a 'train' entry, so it points at val; this dataset is only used for evaluation
    data = {"path": str(OUT), "train": "val/images", "val": "val/images",
            "test": "test/images", "names": {0: "Pothole"}}
    (OUT / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

    print()
    for s in SPLITS:
        f, p, b = totals[s]
        print(f"  {s:4s} total: {f} frames, {p} with potholes, {b} boxes")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()