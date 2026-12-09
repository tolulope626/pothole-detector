import csv                                                      # reads drives.csv
import re                                                       # patterns for zip and frame names
import sys                                                      # sys.exit() stops with a message
import zipfile                                                  # opens the CVAT zip exports
from pathlib import Path                                        # file paths that work on any OS

import cv2                                                      # OpenCV: reads videos, saves frames
import yaml                                                     # writes data.yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]              # scripts/ -> pothole-detector/
ANNOTATIONS = PROJECT_ROOT / "data" / "annotations"             # CVAT exports
DRIVES_CSV = PROJECT_ROOT / "manifests" / "drives.csv"          # which split each video belongs to
VIDEOS = PROJECT_ROOT / "data" / "videos"                       # the original dashcam videos
OUT = PROJECT_ROOT / "data" / "dashcam_eval"                    # the evaluation dataset this script builds
SPLITS = ["val", "test"]                                        # the two hand-labelled splits
ZIP_NAME = re.compile(r"^(val|test)_(.+)_cvat\.zip$")           # e.g. test_0186-2_cvat.zip


def find_video(video_id):
    # returns (drive_id, split, video path) for the video whose name ends with video_id
    # inputs:
    #   video_id: the end of a video's file name, taken from the zip name, e.g. '0186-2'
    with open(DRIVES_CSV, newline="") as f:
        rows = list(csv.DictReader(f))                          # every row of drives.csv
    matches = [r for r in rows
               if Path(r["video_file"].strip()).stem.replace(" ", "-").endswith(video_id)]  # spaces -> dashes, as in zip names
    if len(matches) != 1:                                       # the id must point to exactly one video
        sys.exit(f"Expected one video ending in '{video_id}' in {DRIVES_CSV}, found {len(matches)}")
    r = matches[0]                                              # the one matching video
    return r["drive_id"].strip(), r["split"].strip(), VIDEOS / r["video_file"].strip()  # drive label, split, full video path


def read_cvat_zip(zip_path):
    # returns (all frame numbers in the task, {frame number: label text})
    # inputs:
    #   zip_path: path to one CVAT export, e.g. data/annotations/test_0186-2_cvat.zip
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()                                   # every file name in the zip
        frames = set()                                          # frame numbers in the CVAT task
        for list_file in (n for n in names if n.endswith(".txt") and "/" not in n):   # top-level list of every frame in the task
            for line in zf.read(list_file).decode().splitlines():
                m = re.search(r"frame_(\d+)", line)             # find the frame number in the line
                if m:                                           # line names a frame
                    frames.add(int(m[1]))                       # add it
        labels = {}                                             # frame number -> label text
        for n in names:                                         # one label file per frame that has boxes
            m = re.search(r"^labels/.*frame_(\d+)\.txt$", n)
            if m:                                               # a label file
                labels[int(m[1])] = zf.read(n).decode()         # read its text
    if not frames:                                              # zip had no frame list
        sys.exit(f"{zip_path.name}: no frame list found (expected a <subset>.txt file in the zip)")
    if not set(labels) <= frames:                               # every labelled frame must be in the task
        sys.exit(f"{zip_path.name}: some label files are not in the frame list")
    for frame, text in labels.items():                          # every box must be class 0 with 5 values
        for line in text.splitlines():
            parts = line.split()                                # the line's values
            if parts and (len(parts) != 5 or parts[0] != "0"):
                sys.exit(f"{zip_path.name} frame {frame}: unexpected label line '{line}'")
    return frames, labels


def cut_frames(video, frame_numbers, out_dir, prefix):
    # saves the given frame numbers of a video as JPEGs and returns {frame number: image name}
    # inputs:
    #   video: path to the video file
    #   frame_numbers: the frame numbers to save (from the CVAT task)
    #   out_dir: folder to save the images in
    #   prefix: start of each image name, e.g. 'C_20261207110554_1796660186-2'
    cap = cv2.VideoCapture(str(video))                          # open the video
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))           # total frames in the video
    if max(frame_numbers) >= n_frames:                          # a frame past the end means the export doesn't match the video
        sys.exit(f"{video.name}: frame {max(frame_numbers)} requested but the video has {n_frames}")
    wanted = set(frame_numbers)                                 # the frames we want
    saved = {}                                                  # frame number -> saved image name
    for index in range(max(wanted) + 1):                        # walk through the video once
        if index in wanted:                                     # a labelled frame
            ok, image = cap.read()                              # decode and keep this frame
            if not ok:                                          # decoding failed
                sys.exit(f"{video.name}: could not read frame {index}")
            name = f"{prefix}_f{index:06d}.jpg"                 # e.g. C_20261207110554_1796660186_f000900.jpg
            cv2.imwrite(str(out_dir / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])  # save as a high-quality JPEG
            saved[index] = name                                 # remember its name
        elif not cap.grab():                                    # skip this frame without decoding it
            sys.exit(f"{video.name}: video ended early at frame {index}")
    cap.release()                                               # close the video
    return saved                                                # the saved frames


def main():
    # converts every CVAT export into frames + label files and writes data.yaml
    if OUT.exists():                                            # never overwrite a finished build
        sys.exit(f"{OUT} already exists. To rebuild, delete it first:  rm -rf data/dashcam_eval")
    zips = sorted(p for p in ANNOTATIONS.glob("*_cvat.zip") if ZIP_NAME.match(p.name))  # every correctly named CVAT export
    if not zips:                                                # nothing to build from
        sys.exit(f"No <split>_<id>_cvat.zip files in {ANNOTATIONS}")

    for s in SPLITS:                                            # val and test
        (OUT / s / "images").mkdir(parents=True)                # YOLO layout: images/ and labels/
        (OUT / s / "labels").mkdir(parents=True)

    totals = {s: [0, 0, 0] for s in SPLITS}                     # frames, frames with potholes, boxes
    for zip_path in zips:
        split, video_id = ZIP_NAME.match(zip_path.name).groups()        # e.g. ('test', '0186-2')
        drive_id, csv_split, video = find_video(video_id)       # which video this zip belongs to
        if csv_split != split:                                  # the zip name and drives.csv must agree
            sys.exit(f"{zip_path.name} says '{split}' but drives.csv puts {video.name} in '{csv_split}'")

        frames, labels = read_cvat_zip(zip_path)                # frame list and labels from the zip
        prefix = f"{drive_id}_{video.stem.replace(' ', '-')}"   # e.g. C_20261207110554_1796660186-2
        saved = cut_frames(video, frames, OUT / split / "images", prefix)  # cut those frames from the video
        boxes = 0                                               # boxes in this video
        for frame, image_name in saved.items():                 # write a label file for every frame
            text = labels.get(frame, "")                        # no label file in the zip = no pothole
            (OUT / split / "labels" / image_name.replace(".jpg", ".txt")).write_text(text)  # same name as the image, .txt
            boxes += sum(1 for line in text.splitlines() if line.strip())  # count non-empty lines

        positives = sum(1 for f in saved if labels.get(f, "").strip())   # frames with at least one box
        print(f"  {split:4s} {drive_id:3s} {video.name}: {len(saved)} frames, "
              f"{positives} with potholes, {boxes} boxes")
        totals[split] = [a + b for a, b in zip(totals[split], [len(saved), positives, boxes])]  # add to the split's totals

    # Ultralytics needs a 'train' entry, so it points at val; this dataset is only used for evaluation
    data = {"path": str(OUT), "train": "val/images", "val": "val/images",
            "test": "test/images", "names": {0: "Pothole"}}
    (OUT / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))  # evaluate.py reads this file

    print()                                                     # blank line
    for s in SPLITS:                                            # summary per split
        f, p, b = totals[s]                                     # frames, pothole frames, boxes
        print(f"  {s:4s} total: {f} frames, {p} with potholes, {b} boxes")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":                                      # only runs main() when started as a script
    main()