import argparse
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"           # shared settings for every run


def main():
    # trains one model: reads the run settings, checks them, then calls Ultralytics
    # read the three things that change between runs from the command line
    parser = argparse.ArgumentParser(description="Train one YOLO model for the experiment.")
    parser.add_argument("--data", required=True, help="path to the dataset's data.yaml")
    parser.add_argument("--model-name", required=True, help="e.g. model1, model2, model3")
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())                    # every other setting comes from the config
    train_cfg = cfg["train"]
    if not train_cfg.get("epochs"):                             # never fall back to a default epoch count
        sys.exit(f"Set train: epochs in {CONFIG} before training.")

    data = (PROJECT_ROOT / args.data).resolve()                 # full path to the dataset's data.yaml
    if not data.exists():
        sys.exit(f"Dataset not found: {data}")

    project = PROJECT_ROOT / "runs" / args.model_name           # e.g. runs/model1
    name = f"seed{args.seed}"                                   # e.g. seed1
    if (project / name).exists():                               # never overwrite a finished run
        sys.exit(f"{project / name} already exists. Delete it or choose another seed.")

    from ultralytics import YOLO  # imported here so the checks above run instantly

    model = YOLO(cfg["model"])                                  # start from the pretrained weights (yolo26n.pt)
    model.train(
        data=str(data),
        epochs=train_cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=train_cfg["batch"],
        optimizer=train_cfg["optimizer"],                       # fixed optimizer, never 'auto'
        lr0=train_cfg["lr0"],
        patience=train_cfg["patience"],                         # 0 = no early stopping
        device=cfg["device"],
        seed=args.seed,
        deterministic=True,                                     # as repeatable as the device allows
        project=str(project),
        name=name,
    )
    print(f"\nTrained model: {project / name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()