import os
import shutil

val_dir = './tiny-imagenet-200/val'
annotations_file = os.path.join(val_dir, 'val_annotations.txt')

if os.path.exists(annotations_file):
    with open(annotations_file, 'r') as f:
        for line in f:
            parts = line.split()
            img_name = parts[0]
            class_id = parts[1]

            # Create class directory
            class_path = os.path.join(val_dir, class_id)
            os.makedirs(class_path, exist_ok=True)

            # Move image
            src = os.path.join(val_dir, 'images', img_name)
            dst = os.path.join(class_path, img_name)
            if os.path.exists(src):
                shutil.move(src, dst)

    # Cleanup
    os.rmdir(os.path.join(val_dir, 'images'))
    print("Validation folder reorganized successfully!")
