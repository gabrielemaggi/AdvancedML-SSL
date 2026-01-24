import argparse
import os
import shutil
from pathlib import Path


def read_classes(classes_file):
    with open(classes_file, 'r') as f:
        classes = [line.strip() for line in f if line.strip()]
    return classes

def process_split(input_img_dir, input_label_dir, output_split_dir, classes):
    """
    Process one split (train/val/test): copy images into class folders based on labels.
    """
    input_img_dir = Path(input_img_dir)
    input_label_dir = Path(input_label_dir)
    output_split_dir = Path(output_split_dir)

    # Create class subdirectories
    for cls in classes:
        (output_split_dir / cls).mkdir(parents=True, exist_ok=True)

    # Process each label file
    for label_file in input_label_dir.glob("*.txt"):
        img_stem = label_file.stem
        # Try common image extensions
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            candidate = input_img_dir / (img_stem + ext)
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            print(f"Warning: No image found for label {label_file}")
            continue

        # Read class IDs from label file
        class_ids = set()
        with open(label_file, 'r') as lf:
            for line in lf:
                parts = line.strip().split()
                if not parts:
                    continue
                try:
                    cls_id = int(parts[0])
                    if 0 <= cls_id < len(classes):
                        class_ids.add(cls_id)
                    else:
                        print(f"Warning: Invalid class ID {cls_id} in {label_file}")
                except ValueError:
                    print(f"Warning: Malformed line in {label_file}: {line}")

        # If no valid classes, skip or assign to "background"? (we skip)
        if not class_ids:
            print(f"Warning: No valid classes in {label_file}, skipping image.")
            continue

        # Copy image to each relevant class folder
        for cls_id in class_ids:
            cls_name = classes[cls_id]
            dest_path = output_split_dir / cls_name / img_path.name
            # Avoid overwriting (unlikely if filenames are unique)
            if not dest_path.exists():
                shutil.copy2(img_path, dest_path)

def main():
    parser = argparse.ArgumentParser(description="Convert YOLO dataset to classification folder structure.")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to YOLO dataset root (contains classes.txt, training/, val/, test/)")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for classification dataset")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    # Read classes
    classes_file = input_dir / "classes.txt"
    if not classes_file.exists():
        raise FileNotFoundError(f"classes.txt not found in {input_dir}")
    classes = read_classes(classes_file)
    print(f"Found {len(classes)} classes: {classes}")

    # Define splits
    splits = {
        "train": ("train/images", "train/labels"),
        "val": ("val/images", "val/labels"),
        "test": ("test/images", "test/labels")
    }

    for split_name, (img_rel, lbl_rel) in splits.items():
        img_dir = input_dir / img_rel
        lbl_dir = input_dir / lbl_rel
        out_dir = output_dir / split_name

        if not img_dir.exists() or not lbl_dir.exists():
            print(f"Skipping {split_name}: missing {img_dir} or {lbl_dir}")
            continue

        print(f"Processing {split_name} split...")
        process_split(img_dir, lbl_dir, out_dir, classes)

    print("✅ Conversion completed!")

if __name__ == "__main__":
    main()
