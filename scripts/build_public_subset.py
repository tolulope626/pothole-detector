import csv
import sys
import yaml
import re
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

# finds the project folder from the location of this script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data" / "public" / "raw"
SPLITS = ["train", "valid", "test"]
MAX_HELDOUT_GROUP = 50          # groups larger than this will be forced into train
TARGET = {"train": 0.70, "valid": 0.15, "test": 0.15}  # share of images per split
SEED = 0                # fixes the random shuffle so the split is the same every run

OUT = PROJECT_ROOT / "data" / "public" / "dashcam"
SPLIT_CSV = PROJECT_ROOT / "manifests" / "public_dashcam_split.csv"


# There are potentially 7 dashcam style families:  (family name , filename, pattern)
# ^   means "at the start of the name"
# \d+ means "one or more digits"
# .*  means "anything"
# -?  means "an optional dash"
# the parentheses ( ) capture pieces such as the vehicle and the date;

FAMILIES = [
    ("GRMN", re.compile(r"GRMN(\d+)-\d+"), lambda m: f"GRMN{m[1]}"),
    ("Busan", re.compile(r"^-?(V\d+)[FB]_HY_\d+_(\d{8})_.*Busan"), lambda m: f"Busan_{m[1]}_{m[2]}"),
    ("DASH_CAM", re.compile(r"DASH_CAM"), lambda m: "DASH_CAM"),
    ("India", re.compile(r"^India_\d+"), lambda m: "India"),
    ("vlcsnap", re.compile(r"^vlcsnap-(\d{4}-\d{2}-\d{2})-"), lambda m: f"vlcsnap_{m[1]}"),
    ("frame", re.compile(r"^frame\d+"), lambda m: "frame"),
    ("AM_PM", re.compile(r"^[AP]M_[A-Za-z]+_(CI\d+)_(\d{8})_"), lambda m: f"{m[1]}_{m[2]}"),
]

FAMILY_NAMES = [family for family, _, _ in FAMILIES]

# Returns teh family name for a dash-cam style image, or None for anything else
def classify(filename):
    for family, pattern, group_rule in FAMILIES:
        m = pattern.search(filename)
        if m:
            return family, group_rule(m)
    return None

# fingerprint of a file's exact bytes. identical files have identical fingerprints
def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


# find every dashcam-style image in the raw dataset. Returns a list of items
def select_images():
    items = []
    for split in SPLITS:
        image_dir = RAW / split / "images"
        for img in sorted(image_dir.glob("*.jpg")):
            result = classify(img.name)
            if result is not None:
                family, group = result
                items.append({"image": img, "family": family, "group": group, "raw_split": split})
    return items

# collect items into groups: {group key: [items]}.
def group_images(items):
    groups = defaultdict(list)
    for item in items:
        groups[item["group"]].append(item)
    return groups


# give every group a split and copy it onto its items. Returns the large groups
def assign_splits(items, groups):

    assignment = {}                       # group key -> split

    # Large groups go straight to train
    big = sorted((g for g in groups if len(groups[g]) > MAX_HELDOUT_GROUP),
                 key=lambda g: -len(groups[g]))
    for g in big:
        assignment[g] = "train"

    # Split each family separately: shuffle its remaining groups (fixed seed) and give
    # each one to the split furthest below the family's own target, as a fraction of it
    rng = random.Random(SEED)
    for family in FAMILY_NAMES:
        family_groups = sorted(g for g in groups if groups[g][0]["family"] == family)
        family_total = sum(len(groups[g]) for g in family_groups)
        target = {s: TARGET[s] * family_total for s in SPLITS}
        count = {s: 0 for s in SPLITS}
        for g in family_groups:
            if g in assignment:           # large groups already in train
                count["train"] += len(groups[g])

        remaining = [g for g in family_groups if g not in assignment]
        rng.shuffle(remaining)
        for g in remaining:
            split = max(SPLITS, key=lambda s: (target[s] - count[s]) / target[s])
            assignment[g] = split
            count[split] += len(groups[g])

    for item in items:
        item["split"] = assignment[item["group"]]
    return big

# return the groups whose images ended up in more than one split (should be none)
def find_leaking_groups(items):
    splits_per_group = defaultdict(set)
    for item in items:
        splits_per_group[item["group"]].add(item["split"])
    return [g for g, s in splits_per_group.items() if len(s) > 1]


# duplicates 
# set item["kept"] = False for valid/test images whose exact copy is in an earlier split.
# train is never changed; duplicates within the same split are kept.
def mark_duplicates(items):
    seen = set()                          # fingerprints from earlier splits
    for s in SPLITS:
        split_fingerprints = set()
        for item in items:
            if item["split"] != s:
                continue
            fingerprint = md5(item["image"])
            item["kept"] = not (s != "train" and fingerprint in seen)
            split_fingerprints.add(fingerprint)
        seen |= split_fingerprints

# Copy each kept image and its label file into data/public/dashcam/<split>/.
def copy_files(items):
    for s in SPLITS:
        (OUT / s / "images").mkdir(parents=True)
        (OUT / s / "labels").mkdir(parents=True)
    for item in items:
        if not item["kept"]:
            continue
        image = item["image"]
        label = RAW / item["raw_split"] / "labels" / f"{image.stem}.txt"
        shutil.copy2(image, OUT / item["split"] / "images" / image.name)
        if label.exists():
            shutil.copy2(label, OUT / item["split"] / "labels" / label.name)


# Write the data.yaml Ultralytics trains from, with the full path to the new dataset.
def write_data_yaml():
    names = yaml.safe_load((RAW / "data.yaml").read_text())["names"]
    data = {
        "path": str(OUT),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(names)},
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))

# Record which split every selected image went to (small text file, kept in Git).
def write_split_csv(items):
    SPLIT_CSV.parent.mkdir(exist_ok=True)
    with open(SPLIT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "family", "group", "raw_split", "split", "kept"])
        for item in items:
            writer.writerow([item["image"].name, item["family"], item["group"],
                             item["raw_split"], item["split"], item["kept"]])


# Report 
# return the report as a list of lines (printed and saved to BUILD_REPORT.txt).
def build_report(items, groups, big):
    lines = []
    total = len(items)
    lines.append(f"Selected {total} dashcam-style images in {len(groups)} groups\n")
    lines.append(f"  {'family':9s} {'images':>6s} {'groups':>6s} {'largest':>7s}")
    for family in FAMILY_NAMES:
        family_groups = [g for g in groups if groups[g][0]["family"] == family]
        n_images = sum(len(groups[g]) for g in family_groups)
        largest = max((len(groups[g]) for g in family_groups), default=0)
        lines.append(f"  {family:9s} {n_images:6d} {len(family_groups):6d} {largest:7d}")

    lines.append(f"\nGroups larger than {MAX_HELDOUT_GROUP} images, assigned to train:")
    for g in big:
        lines.append(f"  {g}: {len(groups[g])}")
    if not big:
        lines.append("  none")

    lines.append(f"\nFinal splits (seed {SEED}):")
    for s in SPLITS:
        n_images = sum(1 for i in items if i["split"] == s)
        n_groups = len({i["group"] for i in items if i["split"] == s})
        lines.append(f"  {s:5s} {n_images:5d} images ({n_images / total * 100:4.1f}%), {n_groups:3d} groups")

    leaking = find_leaking_groups(items)
    lines.append(f"\nGroups in more than one split: {len(leaking)} "
                 f"({'OK' if not leaking else 'PROBLEM: ' + ', '.join(leaking)})")

    lines.append(f"\n  {'family':9s} " + " ".join(f"{s:>6s}" for s in SPLITS))
    for family in FAMILY_NAMES:
        per_split = [sum(1 for i in items if i["family"] == family and i["split"] == s) for s in SPLITS]
        lines.append(f"  {family:9s} " + " ".join(f"{n:6d}" for n in per_split))

    lines.append(f"\nAfter removing exact duplicates across splits:")
    for s in SPLITS:
        dropped = sum(1 for i in items if i["split"] == s and not i["kept"])
        kept = sum(1 for i in items if i["split"] == s and i["kept"])
        lines.append(f"  {s:5s} {kept:5d} images kept, {dropped} dropped")
    return lines

# Main
def main():
    if OUT.exists():
        sys.exit(f"{OUT} already exists. To rebuild, delete it first:  rm -rf data/public/dashcam")

    items = select_images()              # stage 1
    groups = group_images(items)         # stage 2
    big = assign_splits(items, groups)   # stage 3
    mark_duplicates(items)               # stage 4

    copy_files(items)                    # stage 5
    write_data_yaml()
    write_split_csv(items)

    report = "\n".join(build_report(items, groups, big))
    (OUT / "BUILD_REPORT.txt").write_text(report + "\n")
    print(report)
    print(f"\nWrote {OUT}\nWrote {SPLIT_CSV}")


if __name__ == "__main__":
    main()
