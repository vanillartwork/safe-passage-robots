# Collision datasets

The collision experiments use the outdoor bicycle dataset released with
[DroNet](https://github.com/uzh-rpg/rpg_public_dronet#collision-data). The dataset is
downloaded separately and is excluded from version control.

## Download

Run the following commands from the repository root.

Linux or macOS (Bash):

```bash
curl -L -o data/collision.zip https://rpg.ifi.uzh.ch/data/collision.zip
unzip data/collision.zip -d data/
```

Windows (PowerShell):

```powershell
curl.exe -L -o data/collision.zip https://rpg.ifi.uzh.ch/data/collision.zip
Expand-Archive -LiteralPath data/collision.zip -DestinationPath data
```

The preprocessing commands assume the following structure. If extraction creates
a different top-level directory, use that directory as the `--root` argument.

```text
data/collision_dataset/
  training/
    <video>/
      images/
        <frame>.jpg
      labels.txt
  validation/
    <video>/...
  testing/
    <video>/...
```

Each `labels.txt` contains one label per image in frame-number order:
`0` denotes no imminent collision and `1` denotes an imminent collision.
The loader sorts filenames numerically and reads the first label column.

## Preprocessing and splits

From the repository root:

```bash
cd collision_model
python dronet_data.py --root ../data/collision_dataset --cache cache
```

Images are read as grayscale, resized to 320 × 240, and cropped to a 200 × 200
region centred horizontally and aligned with the bottom edge. The cache stores
8-bit images; model inputs are scaled to [0, 1]. Existing cache files are reused,
so use a new cache directory after changing the data or preprocessing.

By default, 15% of the official training videos are held out and added to the
official validation split, using split seed 0. Whole videos are assigned together
to avoid splitting neighbouring frames between training and validation. The
official test split is unchanged. Training and evaluation must use matching
`--holdout` and `--split-seed` values.

Original image filenames are needed for the event analysis. Keep the extracted
dataset after building the cache. See the [results documentation](../results/results.md)
for the evaluation protocol and limitations around missing transition frames.

## PULP-Dronet v3

Download `Dataset_PULP_Dronet_v3.zip` from the [dataset release](https://zenodo.org/records/13348430) and extract it under `data/pulp_v3/`. Choose the archive of original full-resolution images. Each acquisition directory contains images, frame labels in `labels_partitioned.csv` and location information in `characteristics.json`. The dataset labels a collision when an obstacle is in the camera's line of sight and closer than two metres.

From `collision_model/`, run:

```bash
python pulp_data.py --root ../data/pulp_v3/Dataset_PULP_Dronet_v3 --cache cache_pulp
```

Point `--root` at the extracted directory containing the acquisitions. The loader sorts frames by timestamp, applies the same image preprocessing as DroNet and records duplicate or unreadable frames for exclusion. The location-based experiments exclude unknown locations and assign each known location group to one fold. See the [experimental protocol](../results/pulp/README.md).
