import argparse
import os
import random

from sklearn.model_selection import train_test_split


def find_patient_dirs(data_root):
    patient_ids = []
    images_dir = os.path.join(data_root, "imagesTr")
    labels_dir = os.path.join(data_root, "labelsTr")
    if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
        return patient_ids
        
    for f in os.listdir(images_dir):
        if f.endswith("_0000.mha"):
            base_id = f.replace("_0000.mha", "")
            if os.path.exists(os.path.join(labels_dir, f"{base_id}.mha")):
                patient_ids.append(base_id)
    return patient_ids


def main():
    parser = argparse.ArgumentParser(description="Prepare train/val/test splits for ToothFairy2")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    patient_dirs = find_patient_dirs(args.data_root)
    patient_dirs.sort()

    if not patient_dirs:
        raise SystemExit("No patient folders found in data_root")

    train_val, test = train_test_split(patient_dirs, test_size=args.val_ratio, random_state=args.seed)
    train, val = train_test_split(train_val, test_size=args.val_ratio / (1.0 - args.val_ratio), random_state=args.seed)

    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)

    def write_split(name, ids):
        out_path = os.path.join(data_dir, f"{name}.txt")
        with open(out_path, "w") as f:
            for pid in ids:
                f.write(pid + "\n")
        print(f"Wrote {len(ids)} patients to {out_path}")

    write_split("train", train)
    write_split("val", val)
    write_split("test", test)

    print(f"Split counts: train={len(train)}, val={len(val)}, test={len(test)}")


if __name__ == "__main__":
    main()
