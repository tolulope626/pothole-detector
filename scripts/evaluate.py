import argparse
import csv
import statistics
from pathlib import Path

import yaml
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"
RESULTS = PROJECT_ROOT / "results"
TEST_SETS = {                                                   # name -> data.yaml whose 'test' split is evaluated
    "dashcam": PROJECT_ROOT / "data" / "dashcam_eval" / "data.yaml",
    "public": PROJECT_ROOT / "data" / "public" / "dashcam" / "data.yaml",
}
METRICS = ["precision", "recall", "mAP50", "mAP50_95", "fp_per_empty_frame", "empty_frames_with_fp"]


def find_runs(models):
    # returns [(model name, seed, path to best.pt)] for every finished run of the given models
    runs = []
    for model in models:
        for weights in sorted((PROJECT_ROOT / "runs" / model).glob("seed*/weights/best.pt")):
            seed = int(weights.parent.parent.name.removeprefix("seed"))   # runs/model1/seed2/... -> 2
            runs.append((model, seed, weights))
    return runs


def test_images(data_yaml):
    # returns [(image path, has potholes?)] for the test split of a dataset
    data = yaml.safe_load(data_yaml.read_text())
    image_dir = Path(data["path"]) / data["test"]
    images = []
    for img in sorted(image_dir.glob("*.jpg")):
        label = Path(str(img).replace("/images/", "/labels/")).with_suffix(".txt")   # Ultralytics' images/ -> labels/ rule
        has_pothole = label.exists() and label.read_text().strip() != ""
        images.append((img, has_pothole))
    return images


def false_positives(model, images, conf, cfg):
    # runs the model on the pothole-free test frames at a fixed confidence and returns
    # (detections per pothole-free frame, share of pothole-free frames with at least one detection)
    empty = [str(img) for img, has_pothole in images if not has_pothole]
    if not empty:
        return float("nan"), float("nan")
    counts = [len(r.boxes) for r in model.predict(empty, conf=conf, imgsz=cfg["imgsz"], device=cfg["device"],
                                                   stream=True, verbose=False)]    # every detection here is a false alarm
    return sum(counts) / len(counts), sum(1 for c in counts if c > 0) / len(counts)


def evaluate_run(weights, name, data_yaml, conf, cfg):
    # returns one row of metrics for one trained model on one test set
    from ultralytics import YOLO
    model = YOLO(str(weights))
    m = model.val(data=str(data_yaml), split="test", imgsz=cfg["imgsz"], device=cfg["device"],
                  plots=False, verbose=False, project=str(PROJECT_ROOT / "runs" / "eval"),
                  name=name, exist_ok=True)                     # standard detection metrics on labelled frames
    fp_rate, fp_share = false_positives(model, test_images(data_yaml), conf, cfg)
    return {"precision": m.box.mp, "recall": m.box.mr, "mAP50": m.box.map50, "mAP50_95": m.box.map,
            "fp_per_empty_frame": fp_rate, "empty_frames_with_fp": fp_share}


def summarise(values):
    # returns (mean, standard deviation, 95% confidence half-width) using the t distribution
    values = [v for v in values if v == v]                      # drop "not a number" (v == v is False only for NaN)
    n = len(values)
    if n == 0:                                                  # e.g. no pothole-free frames in this test set
        return float("nan"), float("nan"), float("nan")
    mean = statistics.mean(values)
    if n < 2:
        return mean, float("nan"), float("nan")
    sd = statistics.stdev(values)
    half_width = stats.t.ppf(0.975, n - 1) * sd / n ** 0.5     # e.g. t = 4.30 for 3 seeds
    return mean, sd, half_width


def main():
    # evaluates every finished run on every test set, then writes per-run and summary tables
    parser = argparse.ArgumentParser(description="Evaluate all trained models on the test sets.")
    parser.add_argument("--models", nargs="+", default=["model1", "model2", "model3"])
    parser.add_argument("--conf", type=float, default=0.25, help="confidence used for counting false alarms")
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for model, seed, weights in find_runs(args.models):
        for test_name, data_yaml in TEST_SETS.items():
            print(f"Evaluating {model} seed {seed} on {test_name} test ...")
            metrics = evaluate_run(weights, f"{model}_seed{seed}_{test_name}", data_yaml, args.conf, cfg)
            rows.append({"model": model, "seed": seed, "test_set": test_name, **metrics})

    with open(RESULTS / "results_per_run.csv", "w", newline="") as f:   # one row per model x seed x test set
        writer = csv.DictWriter(f, fieldnames=["model", "seed", "test_set", *METRICS])
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    print(f"\n{'test set':8s} {'model':7s} {'seeds':>5s}  " + "  ".join(f"{m:>22s}" for m in METRICS))
    for test_name in TEST_SETS:
        for model in args.models:
            group = [r for r in rows if r["model"] == model and r["test_set"] == test_name]
            if not group:
                continue
            line = {"test_set": test_name, "model": model, "seeds": len(group)}
            cells = []
            for metric in METRICS:
                mean, sd, ci = summarise([r[metric] for r in group])
                line.update({f"{metric}_mean": mean, f"{metric}_sd": sd, f"{metric}_ci95": ci})
                cells.append(f"{mean:6.3f} ± {sd:5.3f} (±{ci:5.3f})")   # mean ± SD (± 95% CI half-width)
            summary.append(line)
            print(f"{test_name:8s} {model:7s} {len(group):5d}  " + "  ".join(f"{c:>22s}" for c in cells))

    with open(RESULTS / "results_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    print(f"\nWrote {RESULTS / 'results_per_run.csv'} and {RESULTS / 'results_summary.csv'}")


if __name__ == "__main__":
    main()