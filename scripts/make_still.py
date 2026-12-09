import argparse                                                 # reads --split, --top, --zoom
import sys                                                      # sys.exit() stops with a message
from pathlib import Path                                        # file paths that work on any OS

import cv2                                                      # OpenCV: reads, crops and saves images
import yaml                                                     # reads experiment.yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]              # scripts/ -> pothole-detector/
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"           # shared settings (imgsz, device)
EVAL = PROJECT_ROOT / "data" / "dashcam_eval"                   # my hand-labelled frames
OUT = PROJECT_ROOT / "data" / "other" / "candidates"            # where the zoomed crops go
TEACHER = PROJECT_ROOT / "runs" / "model1" / "seed0" / "weights" / "best.pt"   # Model 1, seed 0


def largest_potholes(split, top):
    # returns the `top` largest labelled potholes as [(image path, (xc, yc, w, h)), ...]
    # inputs:
    #   split: 'val' or 'test'
    #   top: how many potholes to return
    boxes = []                                                  # (area, image path, box)
    for label in sorted((EVAL / split / "labels").glob("*.txt")):   # one label file per frame
        image = EVAL / split / "images" / f"{label.stem}.jpg"   # the matching frame
        for line in label.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:                                 # skip blank or odd lines
                continue
            xc, yc, w, h = map(float, parts[1:])                # box centre, width, height (0-1)
            boxes.append((w * h, image, (xc, yc, w, h)))
    boxes.sort(key=lambda b: -b[0])                             # biggest first
    return [(image, box) for _, image, box in boxes[:top]]


def zoom_crop(image_path, box, zoom):
    # cuts a square around the pothole and enlarges it to 640 x 640, like a zoomed screenshot
    # inputs:
    #   image_path: the full dashcam frame
    #   box: the pothole as (xc, yc, w, h), fractions of the frame
    #   zoom: crop size as a multiple of the pothole's size (bigger = more road around it)
    img = cv2.imread(str(image_path))                           # full 1920x1080 frame
    H, W = img.shape[:2]                                        # frame height and width in pixels
    xc, yc, w, h = box
    side = max(int(max(w * W, h * H) * zoom), 160)              # square side in pixels, at least 160
    side = min(side, H)                                         # never bigger than the frame
    x0 = int(min(max(xc * W - side / 2, 0), W - side))          # left edge, kept inside the frame
    y0 = int(min(max(yc * H - side / 2, 0), H - side))          # top edge, kept inside the frame
    crop = img[y0:y0 + side, x0:x0 + side]                      # the square around the pothole
    return cv2.resize(crop, (640, 640), interpolation=cv2.INTER_CUBIC)   # enlarge to the model's input size


def main():
    # makes zoomed crops of my largest labelled potholes and shows Model 1's confidence on each
    parser = argparse.ArgumentParser(description="Zoomed stills of my own potholes for the demo.")
    parser.add_argument("--split", default="test", help="val or test")
    parser.add_argument("--top", type=int, default=8, help="how many of the largest potholes to try")
    parser.add_argument("--zoom", type=float, default=4.0, help="crop size as a multiple of the pothole size")
    args = parser.parse_args()

    if not TEACHER.exists():                                    # Model 1 must be trained
        sys.exit(f"Model not found: {TEACHER}")
    OUT.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    cfg = yaml.safe_load(CONFIG.read_text())                    # shared settings, same as training
    model = YOLO(str(TEACHER))

    for k, (image, box) in enumerate(largest_potholes(args.split, args.top), 1):
        still = OUT / f"pothole_frame_{args.split}_{k}.png"     # e.g. pothole_frame_test_1.png
        cv2.imwrite(str(still), zoom_crop(image, box, args.zoom))
        result = model.predict(str(still), conf=0.25, imgsz=cfg["imgsz"],
                               device=cfg["device"], verbose=False)[0]   # does Model 1 see it now?
        confs = [f"{c:.2f}" for c in result.boxes.conf.tolist()]
        print(f"  {still.name}  from {image.name}  "
              f"pothole {box[2] * 1920:.0f}x{box[3] * 1080:.0f} px  ->  "
              f"{'detected ' + ', '.join(confs) if confs else 'not detected'}")
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":                                      # only runs main() when started as a script
    main()