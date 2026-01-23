import os
from shlex import split
from typing import Dict, List, Optional, Tuple
from augumentation import *
import tensorflow as tf


def load_yolo_classification_data(path, spl, img_size=(224, 224), batch_size=128):
    img_dir = path + "/" + spl + "/images"
    label_dir = path + "/" + spl + "/labels"
    image_paths = []
    labels = []
    # Iterate through images
    for img_name in os.listdir(img_dir):
        if img_name.endswith(('.jpg', '.jpeg')):
            img_path = os.path.join(img_dir, img_name)
            label_path = os.path.join(label_dir, img_name.rsplit('.', 1)[0] + '.txt')

            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    # YOLO format: <class_id> <x_center> <y_center> <width> <height>
                    # We only take the first class_id fromthe first line
                    line = f.readline().split()
                    if line:
                        image_paths.append(img_path)
                        # One hot encoding:

                        labels.append(int(line[0]))

    # Convert to tf.data.Dataset
    def process_path(file_path, label):
        img = tf.io.read_file(file_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, img_size)

        label = tf.one_hot(label, depth=924)

        return img / 255.0, label

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    dataset = dataset.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_data_2(data_dir='./dataset/animal-ds', img_height=128, img_width=128, splits=['train', 'test', 'val']):
    # Load class names from classes.txt
    class_names = []
    class_file = os.path.join(data_dir, 'classes.txt')

    if os.path.exists(class_file):
        with open(class_file, 'r') as f:
            class_names = [line.strip() for line in f]
    else:
        raise FileNotFoundError(f"Could not find 'classes.txt' in {data_dir}")

    # Helper to load image and label
    def load_image_and_label(image_path, label_path):
        # Load image
        image = tf.io.read_file(image_path)
        image = tf.image.decode_jpeg(image, channels=3)  # Change to decode_png if using PNG
        image = tf.cast(image, tf.float32) / 255.0  # Normalize to [0, 1]

        # Load label (assuming labels.txt contains one integer per line)
        label = tf.io.read_file(label_path)
        label = tf.strings.to_number(label, tf.int32)
        return image, label

    # Load dataset for each split
    datasets = {}
    for split in splits:
        images_dir = os.path.join(data_dir, split, 'images')
        labels_dir = os.path.join(data_dir, split, 'labels')

        # Get all image filenames
        image_files = tf.io.gfile.glob(os.path.join(images_dir, '*.*'))  # Adjust pattern as needed

        # Create label paths by matching filenames
        label_files = [
            os.path.join(labels_dir, os.path.splitext(os.path.basename(img))[0] + '.txt')
            for img in image_files
        ]

        # Create dataset
        dataset = tf.data.Dataset.from_tensor_slices((image_files, label_files))
        dataset = dataset.map(load_image_and_label)
        datasets[split] = dataset

    return datasets

def find_corrupted_images(data_dir):
    image_extensions = ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp')

    for root, dirs, files in os.walk(data_dir):
        for file in files:
            file_path = os.path.join(root, file)
            if file.lower().endswith(image_extensions):
                try:
                    img_bytes = tf.io.read_file(file_path)
                    tf.io.decode_image(img_bytes)
                except Exception as e:
                    print(f"CORRUPT/INVALID FILE FOUND: {file_path}")
                    os.remove(file_path)
            else:
                if not file.startswith('.'):
                    print(f"NON-IMAGE FILE FOUND: {file_path}")

def load_data_from_folder(data_dir='./dataset/ddata', img_height=128, img_width=128):

    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')



    # Example usage
    corrupted_images = find_corrupted_images(train_dir)
    print("Corrupted images found:", corrupted_images)


    # Check if directories exist
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        raise FileNotFoundError(f"Could not find 'train' or 'test' directories inside {data_dir}")

    # --- Load Training Data ---
    print("Loading training data...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels='inferred',
        label_mode='int',       # Returns integers (0, 1)
        class_names=['angry', 'fear', 'happy', 'sad', 'surprise'], # Explicitly define order: fake=0, real=1
        color_mode='rgb',
        image_size=(img_height, img_width),
        batch_size=256,
        shuffle=True,           # Shuffle training data
        seed=42
    )

    # --- Load Test Data ---
    print("Loading test data...")
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels='inferred',
        label_mode='int',
        class_names=['fake', 'real'],
        color_mode='rgb',
        image_size=(img_height, img_width),
        shuffle=False           # Generally don't shuffle test data
    )

    # Preprocessing step:
    # train_ds = train_ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
    # test_ds = test_ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))

    return train_ds, test_ds

def load_data(data_dir='./dataset/face_class/Data', img_height=48, img_width=48, batch_size=512, split_ratio=0.2, class_names = ['Angry', 'Fear', 'Happy', 'Sad', 'Surprise']):

    corrupted_images = find_corrupted_images(data_dir)
    if corrupted_images:
        print(f"Warning: Found {len(corrupted_images)} corrupted images.")
        for p in corrupted_images: os.remove(p)

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Could not find directory: {data_dir}")

    print(f"Loading data from {data_dir} with a {split_ratio} validation split...")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=split_ratio,
        subset="training",
        seed=123,  # SEED IS CRITICAL: Must match validation loader!
        image_size=(img_height, img_width),
        batch_size=batch_size,
        class_names=class_names,
        label_mode='categorical'
    )

    # --- Load Test/Validation Data (subset='validation') ---
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=split_ratio,
        subset="validation",
        seed=123,  # SEED IS CRITICAL: Must match train loader!
        image_size=(img_height, img_width),
        batch_size=batch_size,
        class_names=class_names,
        label_mode='categorical'
    )

    # --- Optimization & Preprocessing ---
    # Cache and prefetch for performance
    AUTOTUNE = tf.data.AUTOTUNE

    # Rescaling (0-255 -> 0-1)
    normalization_layer = tf.keras.layers.Rescaling(1./255)

    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y)) \
                       .cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)

    # train_ds = train_ds.map(mix_up, num_parallel_calls=AUTOTUNE)

    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y)) \
                   .cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds
