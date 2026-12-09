import csv                                                      # writes the split record
import hashlib                                                  # MD5 fingerprints for duplicates
import random                                                   # seeded shuffle of groups
import re                                                       # filename patterns
import shutil                                                   # copies images and labels
import sys                                                      # sys.exit() stops with a message
from collections import defaultdict                             # dict that creates missing keys automatically
from pathlib import Path                                        # file paths that work on any OS

import yaml                                                     # reads/writes data.yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]             # scripts/ -> pothole-detector/
RAW = PROJECT_ROOT / "data" / "public" / "raw"                  # the Roboflow download, untouched
OUT = PROJECT_ROOT / "data" / "public" / "dashcam"              # the subset this script builds
SPLIT_CSV = PROJECT_ROOT / "manifests" / "public_dashcam_split.csv"   # record of every image's split
SPLITS = ["train", "valid", "test"]    # Roboflow's folder names
TARGET = {"train": 0.70, "valid": 0.15, "test": 0.15}  # share of images per split
MAX_HELDOUT_GROUP = 50  # groups larger than this always go to train
SEED = 0                # fixes the random shuffle so the split is the same every run

# The seven dashcam-style families: (family name, filename pattern, group rule).
# The group rule builds the group key from the parts captured in brackets by the pattern:
# m[1] is the first captured part, m[2] the second.
FAMILIES = [
    ("GRMN", re.compile(r"GRMN(\d+)-\d+"), lambda m: f"GRMN{m[1]}"),                                  # Garmin clip id
    ("Busan", re.compile(r"^-?(V\d+)[FB]_HY_\d+_(\d{8})_.*Busan"), lambda m: f"Busan_{m[1]}_{m[2]}"),  # vehicle + date
    ("DASH_CAM", re.compile(r"DASH_CAM"), lambda m: "DASH_CAM"),                                       # one video
    ("India", re.compile(r"^India_\d+"), lambda m: "India"),                                           # one group
    ("vlcsnap", re.compile(r"^vlcsnap-(\d{4}-\d{2}-\d{2})-"), lambda m: f"vlcsnap_{m[1]}"),            # screenshot date
    ("frame", re.compile(r"^frame\d+"), lambda m: "frame"),                                            # one video
    ("AM_PM", re.compile(r"^[AP]M_[A-Za-z]+_(CI\d+)_(\d{8})_"), lambda m: f"{m[1]}_{m[2]}"),           # camera + date
]
FAMILY_NAMES = [family for family, _, _ in FAMILIES]           # just the names, for loops and tables


# helpers

def classify(filename):
    # returns (family, group) for a dashcam-style image, or None for anything else
    # inputs:
    #   filename: an image's file name, e.g. 'GRMN0042-17.jpg'
    for family, pattern, group_rule in FAMILIES:
        m = pattern.search(filename)                            # try this family's pattern
        if m:                                                   # first family whose pattern matches
            return family, group_rule(m)
    return None                                                 # not dashcam-style: left out


def md5(path):
    # fingerprint of a file's exact bytes; identical files have identical fingerprints
    # inputs:
    #   path: the file to fingerprint
    return hashlib.md5(path.read_bytes()).hexdigest()


# select images
def select_images():
    # finds every dashcam-style image in the raw dataset and returns a list of items
    # inputs:
    #   none: reads the raw Roboflow download in data/public/raw/
    items = []                                                  # one dict per selected image
    for split in SPLITS:                                        # look in all three original splits
        image_dir = RAW / split / "images"
        for img in sorted(image_dir.glob("*.jpg")):            # sorted so the order is the same every run
            result = classify(img.name)
            if result is not None:                              # skip images outside the seven families
                family, group = result
                items.append({"image": img, "family": family, "group": group, "raw_split": split})
    return items


# group images
def group_images(items):
    # collects items into groups: {group key: [items]}
    # inputs:
    #   items: the image dicts from select_images()
    groups = defaultdict(list)                                  # a new key starts with an empty list
    for item in items:
        groups[item["group"]].append(item)                     # add the image to its video's group
    return groups


# re-split
def assign_splits(items, groups):
    # gives every group a split, copies it onto its items, and returns the large groups
    # inputs:
    #   items: the image dicts (each gets a 'split' key)
    #   groups: {group key: [items]} from group_images()
    assignment = {}                       # group key -> split

    # large groups go straight to train
    big = sorted((g for g in groups if len(groups[g]) > MAX_HELDOUT_GROUP),
                 key=lambda g: -len(groups[g]))                 # largest first, for the report
    for g in big:
        assignment[g] = "train"

    # split each family separately: shuffle its remaining groups (fixed seed) and give
    # each one to the split furthest below the family's own target, as a fraction of it
    rng = random.Random(SEED)                                   # one generator for every family, so the split is repeatable
    for family in FAMILY_NAMES:
        family_groups = sorted(g for g in groups if groups[g][0]["family"] == family)   # this family's groups
        family_total = sum(len(groups[g]) for g in family_groups)   # this family's images
        target = {s: TARGET[s] * family_total for s in SPLITS}  # e.g. 70% of this family's images for train
        count = {s: 0 for s in SPLITS}                          # images given to each split so far
        for g in family_groups:
            if g in assignment:           # large groups already in train
                count["train"] += len(groups[g])

        remaining = [g for g in family_groups if g not in assignment]   # small groups still to place
        rng.shuffle(remaining)                                  # random order, same every run
        for g in remaining:
            split = max(SPLITS, key=lambda s: (target[s] - count[s]) / target[s])   # split missing the largest share of its target
            assignment[g] = split                               # the whole group goes to one split
            count[split] += len(groups[g])                      # update that split's total

    for item in items:                                          # every image takes its group's split
        item["split"] = assignment[item["group"]]
    return big


def find_leaking_groups(items):
    # returns the groups whose images ended up in more than one split (should be none)
    # inputs:
    #   items: the image dicts, after assign_splits()
    splits_per_group = defaultdict(set)                         # group -> set of splits it appears in
    for item in items:
        splits_per_group[item["group"]].add(item["split"])
    return [g for g, s in splits_per_group.items() if len(s) > 1]


# handle duplicates
def mark_duplicates(items):
    # sets item["kept"] = False for valid/test images whose exact copy is in an earlier split;
    # train is never changed, and duplicates within the same split are kept
    # inputs:
    #   items: the image dicts, after assign_splits() (each gets a 'kept' key)
    seen = set()                          # fingerprints from earlier splits
    for s in SPLITS:                                            # train first, then valid, then test
        split_fingerprints = set()                              # fingerprints in this split
        for item in items:
            if item["split"] != s:                              # only this split's images
                continue
            fingerprint = md5(item["image"])
            item["kept"] = not (s != "train" and fingerprint in seen)   # drop a valid/test copy of an earlier image
            split_fingerprints.add(fingerprint)
        seen |= split_fingerprints                              # added only after the whole split is done


# write
def copy_files(items):
    # copies each kept image and its label file into data/public/dashcam/<split>/
    # inputs:
    #   items: the image dicts, after mark_duplicates()
    for s in SPLITS:
        (OUT / s / "images").mkdir(parents=True)                # YOLO layout: images/ and labels/
        (OUT / s / "labels").mkdir(parents=True)
    for item in items:
        if not item["kept"]:                                    # skip dropped duplicates
            continue
        image = item["image"]
        label = RAW / item["raw_split"] / "labels" / f"{image.stem}.txt"   # same name, .txt
        shutil.copy2(image, OUT / item["split"] / "images" / image.name)   # into its new split
        if label.exists():                                      # some images have no label file
            shutil.copy2(label, OUT / item["split"] / "labels" / label.name)


def write_data_yaml():
    # writes the data.yaml Ultralytics trains from, with the full path to the new dataset
    # inputs:
    #   none: uses the RAW and OUT folders at the top of the file
    names = yaml.safe_load((RAW / "data.yaml").read_text())["names"]        # class names from the raw download
    data = {
        "path": str(OUT),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {i: name for i, name in enumerate(names)},     # e.g. {0: "Pothole"}
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))


def write_split_csv(items):
    # records which split every selected image went to (small text file, kept in Git)
    # inputs:
    #   items: the image dicts, after mark_duplicates()
    SPLIT_CSV.parent.mkdir(exist_ok=True)
    with open(SPLIT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "family", "group", "raw_split", "split", "kept"])   # header row
        for item in items:
            writer.writerow([item["image"].name, item["family"], item["group"],
                             item["raw_split"], item["split"], item["kept"]])


# report
def build_report(items, groups, big):
    # returns the report as a list of lines (printed and saved to BUILD_REPORT.txt)
    # inputs:
    #   items: the finished image dicts
    #   groups: {group key: [items]}
    #   big: the large groups sent straight to train
    lines = []
    total = len(items)
    lines.append(f"Selected {total} dashcam-style images in {len(groups)} groups\n")
    lines.append(f"  {'family':9s} {'images':>6s} {'groups':>6s} {'largest':>7s}")
    for family in FAMILY_NAMES:                                 # one row per family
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
    for s in SPLITS:                                            # images, share and groups per split
        n_images = sum(1 for i in items if i["split"] == s)
        n_groups = len({i["group"] for i in items if i["split"] == s})
        lines.append(f"  {s:5s} {n_images:5d} images ({n_images / total * 100:4.1f}%), {n_groups:3d} groups")

    leaking = find_leaking_groups(items)                        # the leakage check: should be empty
    lines.append(f"\nGroups in more than one split: {len(leaking)} "
                 f"({'OK' if not leaking else 'PROBLEM: ' + ', '.join(leaking)})")

    lines.append(f"\n  {'family':9s} " + " ".join(f"{s:>6s}" for s in SPLITS))
    for family in FAMILY_NAMES:                                 # family x split table
        per_split = [sum(1 for i in items if i["family"] == family and i["split"] == s) for s in SPLITS]
        lines.append(f"  {family:9s} " + " ".join(f"{n:6d}" for n in per_split))

    lines.append(f"\nAfter removing exact duplicates across splits:")
    for s in SPLITS:
        dropped = sum(1 for i in items if i["split"] == s and not i["kept"])
        kept = sum(1 for i in items if i["split"] == s and i["kept"])
        lines.append(f"  {s:5s} {kept:5d} images kept, {dropped} dropped")
    return lines



def main():
    # runs the five stages in order, then prints and saves the report
    if OUT.exists():                                            # safety: never overwrite a finished dataset
        sys.exit(f"{OUT} already exists. To rebuild, delete it first:  rm -rf data/public/dashcam")

    items = select_images()              # stage 1
    groups = group_images(items)         # stage 2
    big = assign_splits(items, groups)   # stage 3
    mark_duplicates(items)               # stage 4

    copy_files(items)                    # stage 5
    write_data_yaml()
    write_split_csv(items)

    report = "\n".join(build_report(items, groups, big))         # summary of what was built
    (OUT / "BUILD_REPORT.txt").write_text(report + "\n")
    print(report)
    print(f"\nWrote {OUT}\nWrote {SPLIT_CSV}")


if __name__ == "__main__":                                      # only runs main() when started as a script
    main()
