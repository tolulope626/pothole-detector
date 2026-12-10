POTHOLE DETECTION FROM DASHCAM VIDEO
COMP3106 Introduction to Artificial Intelligence, Fall 2026
Tolulope Egbetokun (101208165)
GitHub: https://github.com/tolulope626/pothole-detector

Can a pothole detector trained on a public dataset be improved on my own
dashcam footage without manual labels? And when the detector labels footage
for itself, is it better to trust single-frame confidence or confidence
smoothed across frames?


MODELS
------
Model 1   Public images only (supervised learning). No pseudo-labels.
Model 2   Public images + my unlabelled footage (self-training).
          Pseudo-labels: per-frame confidence >= tau.
Model 3   Public images + my unlabelled footage (self-training).
          Pseudo-labels: ByteTrack + confidence averaged over 15 frames >= tau.

All models are YOLO26-nano, trained with identical settings
(configs/experiment.yaml) and 3 seeds each (0, 1, 2).


MAIN RESULTS (mean +/- SD over 3 seeds)
---------------------------------------
Model   Public test mAP50   Dashcam test mAP50   False alarms per pothole-free dashcam frame
1       0.698 +/- 0.001     ~0                   0.241 +/- 0.120
2       0.687 +/- 0.020     ~0                   0.032 +/- 0.047
3       0.700 +/- 0.007     ~0                   0.000 +/- 0.000

Full tables are in results/. See the report for the analysis: the domain gap
is mainly due to pothole size at the model's input.


PROJECT STRUCTURE
-----------------
configs/experiment.yaml             shared training settings (model, image size, epochs, seeds, device)
manifests/drives.csv                which dashcam video belongs to which split
manifests/public_dashcam_split.csv  family, video group and split of every public image
scripts/build_public_subset.py      select dashcam-style public images, re-split by video group, remove duplicates
scripts/inspect_dataset.py          dataset checks (labels, sizes, duplicates); optional, not part of the pipeline
scripts/train.py                    train one model with the shared settings
scripts/extract_frames.py           extract frames from my dashcam videos
scripts/build_dashcam_eval.py       build the labelled dashcam val/test sets from CVAT exports
scripts/pseudolabel_threshold.py    Model 2 pseudo-labels (per-frame threshold)
scripts/pseudolabel_temporal.py     Model 3 pseudo-labels (ByteTrack + temporal smoothing)
scripts/evaluate.py                 evaluate every model and seed on both test sets
scripts/demo_video.py               side-by-side comparison video of all models
scripts/make_still.py               zoomed crops of my labelled potholes, with Model 1's confidence
demo_project.py                     menu used for the project demo
results/                            results_per_run.csv, results_summary.csv, results_table.txt
runs/model*/seed*/weights/best.pt   trained weights for every model and seed (in the submitted zip, not on GitHub)


DATA (NOT ON GITHUB)
--------------------
The data/ folder (about 4.2 GB) is too large for GitHub and the submission.

Option A, full data folder: the download link is given in the project
report and the course submission (not published here). Unzip it in the
project folder so that the folder is pothole-detector/data/.

Option B, rebuild the public data yourself: download the Smartathon
"New pothole detection" dataset, version 2, in YOLOv8 format, from Roboflow
Universe (https://universe.roboflow.com/smartathon/new-pothole-detection).
Unzip it so the folders look like this:

    data/public/raw/data.yaml
    data/public/raw/train/images/   data/public/raw/train/labels/
    data/public/raw/valid/images/   data/public/raw/valid/labels/
    data/public/raw/test/images/    data/public/raw/test/labels/

My dashcam videos (data/videos/) and CVAT label exports (data/annotations/)
are only available through Option A. Without them, only the public-data
parts of the pipeline can be run (Steps 2-3 and the public half of Step 7).

A third-party dashcam clip was used in the demo only and is not distributed.


EXPECTED FOLDER LAYOUT (after Option A)
---------------------------------------
data/public/raw/                    original Roboflow download
data/public/dashcam/                dashcam-style subset (made by Step 2)
data/videos/                        my 9 dashcam .MOV files, named as in manifests/drives.csv
data/annotations/                   CVAT exports: val_3466_cvat.zip, val_1729_cvat.zip,
                                    val_3391_cvat.zip, test_0186_cvat.zip, test_0186-2_cvat.zip
data/frames/adapt/                  unlabelled adaptation frames (made by Step 4)
data/dashcam_eval/                  labelled dashcam val/test sets (made by Step 5)
data/pseudo/                        pseudo-labelled datasets (made by Steps 6 and 7)



QUICK START A: USE THE PROVIDED TRAINED MODELS (no training)
-------------------------------------------------------------
Takes a few minutes. Needs the runs/ folder from the submitted zip and the
data folder (Option A).

1. Set up the environment (see STEP 1 below).
2. Make sure these exist:
       runs/model1/seed0/weights/best.pt  (and seed1, seed2; same for model2, model3)
       data/public/dashcam/
       data/dashcam_eval/
3. Re-create the results tables:
       python scripts/evaluate.py
   Output: results/results_per_run.csv and results/results_summary.csv
4. Run the demo menu:
       python demo_project.py



QUICK START B: FULL PIPELINE FROM SCRATCH
------------------------------------------------------------
Run every command from the project folder (pothole-detector/) with the
virtual environment active. Run the steps in this order: each one uses the
output of the one before it.

Rules the scripts enforce, to protect earlier results:
- train.py stops if runs/<model>/seed<N>/ already exists. Delete that folder
  to retrain.
- The pseudo-label scripts stop if their output folder in data/pseudo/
  already exists. Delete it to redo it.
- Models 2 and 3 for seed N use Model 1 seed N as the teacher, so all
  Model 1 seeds must be trained first.

There are 9 trainings in total (3 models x 3 seeds), 50 epochs each.


STEP 1. Set up the environment (once)
    python3 -m venv .venv
    source .venv/bin/activate              (Windows: .venv\Scripts\activate)
    pip install --upgrade pip
    pip install -r requirements.txt

    Check the device in configs/experiment.yaml:
        device: mps      Apple Silicon Mac (used for this project)
        device: 0        NVIDIA GPU (CUDA)
        device: cpu      any machine (much slower)

    The pretrained weights yolo26n.pt download automatically the first time.


STEP 2. Build the public dashcam subset
    python scripts/build_public_subset.py
    Output: data/public/dashcam/ (1,282 train / 119 val / 135 test images),
            manifests/public_dashcam_split.csv, a build report printed on screen.


STEP 3. Train Model 1 (all three seeds)
    for s in 0 1 2; do
        python scripts/train.py --data data/public/dashcam/data.yaml --model-name model1 --seed $s
    done
    Output: runs/model1/seed0/, seed1/, seed2/ (each with weights/best.pt)


STEP 4. Extract the unlabelled adaptation frames from my videos
    python scripts/extract_frames.py --split adapt --every 0.5
    Output: data/frames/adapt/ (498 frames, 2 per second)


STEP 5. Build the labelled dashcam evaluation sets from the CVAT exports
    python scripts/build_dashcam_eval.py
    Output: data/dashcam_eval/ (val: 492 frames, test: 364 frames) and its data.yaml


STEP 6. Model 2: per-frame threshold pseudo-labels, then training (all seeds)
    for s in 0 1 2; do
        python scripts/pseudolabel_threshold.py --seed $s --tau 0.5
        python scripts/train.py --data data/pseudo/model2_seed${s}_t0.50/data.yaml --model-name model2 --seed $s
    done
    Output: data/pseudo/model2_seed<N>_t0.50/ and runs/model2/seed<N>/


STEP 7. Model 3: ByteTrack + temporal smoothing pseudo-labels, then training (all seeds)
    for s in 0 1 2; do
        python scripts/pseudolabel_temporal.py --seed $s --tau 0.5 --window 15
        python scripts/train.py --data data/pseudo/model3_seed${s}_t0.50_w15/data.yaml --model-name model3 --seed $s
    done
    Output: data/pseudo/model3_seed<N>_t0.50_w15/ and runs/model3/seed<N>/
    Note: this step reads the full videos at 60 fps, so it is slower than Step 6.


STEP 8. Evaluate every model and seed on both test sets
    python scripts/evaluate.py
    Output: results/results_per_run.csv, results/results_summary.csv
    (mean, SD and 95% confidence interval per model and test set)

    To evaluate only some models:  python scripts/evaluate.py --models model1 model2


STEP 9 (optional). Demo and extra figures
    python demo_project.py
        Menu of results, images and videos. Choose p first to pre-build
        everything, then q to quit.
        Options 5-7 use the third-party clip and still images in data/other/,
        which are not distributed; they print a message and return to the
        menu if the files are missing.

    python scripts/demo_video.py --video data/videos/<file>.MOV --seed 0
        Side-by-side video of all three models (see --help for crop, size,
        start time and length).

    python scripts/make_still.py
        Crops and enlarges the 8 largest labelled test potholes and prints
        whether Model 1 detects each one. Output: data/other/candidates/


HELP
----
Every script lists its options with:
    python scripts/<name>.py --help

Common problems:
- "already exists": a previous run is there; delete that folder to redo it.
- "Teacher not found": train Model 1 for that seed first (Step 3).
- "No frames in data/frames/adapt": run Step 4 first.
- A video will not open: check its file name matches manifests/drives.csv.