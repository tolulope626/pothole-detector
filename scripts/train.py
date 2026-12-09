import argparse                                                 # reads --data, --model-name, --seed
import sys                                                      # sys.exit() stops with a message
from pathlib import Path                                        # file paths that work on any OS

import yaml                                                     # reads experiment.yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]              # scripts/ -> pothole-detector/
CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"           # shared settings for every run


def main():
    # trains one model: reads the run settings, checks them, then calls Ultralytics
    # read the three things that change between runs from the command line
    parser = argparse.ArgumentParser(description="Train one YOLO model for the experiment.")
    parser.add_argument("--data", required=True, help="path to the dataset's data.yaml")  # which dataset to train on
    parser.add_argument("--model-name", required=True, help="e.g. model1, model2, model3")  # names the output folder
    parser.add_argument("--seed", type=int, required=True)      # random seed: 0, 1 or 2
    args = parser.parse_args()                                  # read them

    cfg = yaml.safe_load(CONFIG.read_text())                    # every other setting comes from the config
    train_cfg = cfg["train"]                                    # the 'train:' section of the config
    if not train_cfg.get("epochs"):                             # never fall back to a default epoch count
        sys.exit(f"Set train: epochs in {CONFIG} before training.")

    data = (PROJECT_ROOT / args.data).resolve()                 # full path to the dataset's data.yaml
    if not data.exists():                                       # wrong path
        sys.exit(f"Dataset not found: {data}")                  # stop with a message

    project = PROJECT_ROOT / "runs" / args.model_name           # e.g. runs/model1
    name = f"seed{args.seed}"                                   # e.g. seed1
    if (project / name).exists():                               # never overwrite a finished run
        sys.exit(f"{project / name} already exists. Delete it or choose another seed.")

    from ultralytics import YOLO                                # imported here so the checks above run instantly

    model = YOLO(cfg["model"])                                  # start from the pretrained weights (yolo26n.pt)
    model.train(                                                # start training
        data=str(data),                                         # the dataset's data.yaml
        epochs=train_cfg["epochs"],                             # 50 passes over the data
        imgsz=cfg["imgsz"],                                     # input size 640 px
        batch=train_cfg["batch"],                               # 16 images per step
        optimizer=train_cfg["optimizer"],                       # fixed optimizer, never 'auto'
        lr0=train_cfg["lr0"],                                   # starting learning rate (0.01)
        patience=train_cfg["patience"],                         # 0 = no early stopping
        device=cfg["device"],                                   # mps = the Mac's GPU
        seed=args.seed,                                         # this run's seed
        deterministic=True,                                     # as repeatable as the device allows
        project=str(project),                                   # saves to runs/<model-name>/
        name=name,                                              # .../seed<N>/
    )
    print(f"\nTrained model: {project / name / 'weights' / 'best.pt'}")  # where the best weights were saved


if __name__ == "__main__":                                      # only runs main() when started as a script
    main()