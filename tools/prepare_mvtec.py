# Rebuild the standard MVTec AD directory structure from a FiftyOne export.
# Reads samples.json (JSON-lines) and copies images/masks into
#   <save-folder>/<category>/{train/good, test/<defect>, ground_truth/<defect>}

import argparse
import json
import re
import shutil
from pathlib import Path

IMAGE_SHARD_RE = re.compile(r"(data_\d+)/([^/\"']+\.png)")
MASK_SHARD_RE = re.compile(r"(defect_mask_\d+)/([^/\"']+\.png)")

def build_index(base: Path):
    index = {}
    for p in base.rglob("*.png"):
        index.setdefault(p.name, []).append(p)
    return index

def resolve(index, fname, shard):
    candidates = index.get(fname, [])
    if len(candidates) == 1:
        return candidates[0]
    if shard:
        hits = [c for c in candidates if c.parent.name == shard]
        if len(hits) == 1:
            return hits[0]
    if len(candidates) > 1:
        print(f"Warning: ambiguous basename {fname} ({len(candidates)} matches), skipped")
    return None

def main():
    parser = argparse.ArgumentParser(description="Prepare MVTec AD from FiftyOne export")
    parser.add_argument(
        "--export-folder",
        default="./mvtec-ad",
        type=Path,
        help="path to the FiftyOne export root (contains data/ and fields/)",
    )
    parser.add_argument(
        "--samples-file",
        default="./mvtec-ad/samples.json",
        type=Path,
        help="path to samples.json (JSON-lines)",
    )
    parser.add_argument(
        "--save-folder",
        default="./datasets/mvtec_ad",
        type=Path,
        help="target root of the rebuilt MVTec AD dataset",
    )
    args = parser.parse_args()

    root = args.export_folder
    save = args.save_folder
    img_index = build_index(root / "data")
    mask_index = build_index(root / "fields" / "defect_mask")
    print(f"Indexed {sum(len(v) for v in img_index.values())} images, "
          f"{sum(len(v) for v in mask_index.values())} masks")

    n_img, n_mask, n_missing_img, n_missing_mask = 0, 0, 0, 0
    per_cat = {}

    with open(args.samples_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    records = loaded["samples"] if isinstance(loaded, dict) else loaded
    print(f"Loaded {len(records)} sample records")

    for line_no, rec in enumerate(records, 1):
            category = rec["category"]["label"]
            defect_label = (rec.get("defect") or {}).get("label", "good")
            split = rec["split"]
            image_name = Path(rec["filepath"]).name
            shard_m = IMAGE_SHARD_RE.search(rec["filepath"])
            shard = shard_m.group(1) if shard_m else None

            img_src = resolve(img_index, image_name, shard)
            if img_src is None:
                print(f"Warning: line {line_no}: image not found: {image_name}")
                n_missing_img += 1
                continue

            if split == "train":
                if defect_label != "good":
                    print(f"Warning: line {line_no}: train sample with defect {defect_label}")
                dst_dir = save / category / "train" / "good"
                mask_dst_dir = None
            else:
                dst_dir = save / category / "test" / defect_label
                mask_dst_dir = save / category / "ground_truth" / defect_label

            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(img_src, dst_dir / image_name)
            n_img += 1

            stats = per_cat.setdefault(
                category, {"train": 0, "test_good": 0, "test_bad": 0, "masks": 0}
            )
            if split == "train":
                stats["train"] += 1
            elif defect_label == "good":
                stats["test_good"] += 1
            else:
                stats["test_bad"] += 1

            if defect_label != "good" and mask_dst_dir is not None:
                mask_field = rec.get("defect_mask") or {}
                mask_path = mask_field.get("mask_path")
                if mask_path:
                    mask_name = Path(mask_path).name
                    mask_shard_m = MASK_SHARD_RE.search(mask_path)
                    mask_shard = mask_shard_m.group(1) if mask_shard_m else None
                    mask_src = resolve(mask_index, mask_name, mask_shard)
                    if mask_src is not None:
                        mask_dst_dir.mkdir(parents=True, exist_ok=True)
                        mask_dst = mask_dst_dir / f"{Path(image_name).stem}_mask.png"
                        shutil.copyfile(mask_src, mask_dst)
                        n_mask += 1
                        stats["masks"] += 1
                    else:
                        print(f"Warning: line {line_no}: mask not found: {mask_name}")
                        n_missing_mask += 1
                else:
                    print(f"Warning: line {line_no}: no mask_path for {image_name}")
                    n_missing_mask += 1

    print("\n===== Summary =====")
    for cat in sorted(per_cat):
        s = per_cat[cat]
        print(f"{cat:15s} train={s['train']:4d} test_good={s['test_good']:3d} "
              f"test_bad={s['test_bad']:3d} masks={s['masks']:3d}")
    print(f"\nTotal images copied: {n_img} (expect 5354)")
    print(f"Total masks copied:  {n_mask} (expect 1258)")
    print(f"Missing images: {n_missing_img}, missing masks: {n_missing_mask}")

if __name__ == "__main__":
    main()