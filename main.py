import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from data_loader import *
from torchinfo import summary

# tf.config.optimizer.set_jit(True)
strategy = tf.distribute.MirroredStrategy()
print(f"Number of devices: {strategy.num_replicas_in_sync}")

# Costanti
IMG_HEIGHT = 64
IMG_WIDTH = 64
NUM_CLASSES = 200
BATCH_SIZE = 256
EPOCHS = 50

# Load dataset
# load_yolo_classification_data
# train_ds = load_yolo_classification_data(
#    path="../dataset/animal-ds/",
#    spl="train",
#    img_size=(IMG_HEIGHT, IMG_WIDTH)
#)
#val_ds = load_yolo_classification_data(
#    path="../dataset/animal-ds/",
#    spl="val",
#    img_size=(IMG_HEIGHT, IMG_WIDTH)
#)

# Configuration
DATA_DIR = './dataset/tiny-imagenet-200'
IMG_SIZE = (64, 64) # Tiny ImageNet native size
BATCH_SIZE = 128

def process_path(file_path, label):
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, img_size) / 255.0
    label = tf.one_hot(label, depth=200)
    return img, label

# Load Training Data
train_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/train",
    label_mode='categorical', # Use 'categorical' if you want one-hot
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Load Validation Data
val_ds = tf.keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/val",
    label_mode='categorical',
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Performance Optimization
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE).cache()
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE).cache()

# Modello
def create_pretrained_mobilenet(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

    # Data augumentation
    x = layers.RandomFlip("horizontal")(x)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet', # Pretrained!
        pooling='avg'
    )
    # 3. UNFREEZE the base model first
    base_model.trainable = True
    fine_tune_at = 20
    # 4. Freeze all layers EXCEPT the last 'fine_tune_at' layers
    split_index = len(base_model.layers) - fine_tune_at

    # Loop through the first 'split_index' layers and freeze them
    for layer in base_model.layers[:split_index]:
        layer.trainable = False

    # Print to verify (optional)
    print(f"Total base layers: {len(base_model.layers)}")
    print(f"Training last {fine_tune_at} layers.")

    # Option: Freeze the base initially to protect pretrained weights
    # base_model.trainable = False

    x = base_model(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs)

def create_mobilenet_v2(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)

    # 1. Data augmentation
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)

    # 2. MobileNetV2 Base
    # We set include_top=False to remove the original 1000-class classifier
    # weights=None trains from scratch; use weights='imagenet' for transfer learning
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=None,
        pooling='avg'
    )

    # base_model = tf.keras.applications.MobileNetV3Small(
    #     input_shape=input_shape,
    #     include_top=False,
    #     weights=None,
    #     pooling='avg'
    # )

    x = base_model(x)
    # 3. Final Head
    x = layers.Dropout(0.2)(x) # MobileNetV2 usually uses lower dropout
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="MobileNetV2_TinyImageNet")


with strategy.scope():
    # model = create_pretrained_mobilenet(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), num_classes=NUM_CLASSES)
    model = create_mobilenet_v2(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), num_classes=NUM_CLASSES)

    model.compile(
         optimizer=keras.optimizers.Adam(learning_rate=1e-3),
         loss='categorical_crossentropy',
         metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=5, name="top_5_acc")]
    )

model.summary(expand_nested=True)

callbacks = [
    keras.callbacks.ModelCheckpoint("best_animal_model.keras", save_best_only=True, monitor="val_loss"),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
]

print(f"Starting training on {strategy.num_replicas_in_sync} GPUs...")
history = model.fit(
    train_ds,
    epochs=EPOCHS,
    validation_data=val_ds,
    callbacks=callbacks
)

print("Saving final model...")
model.save("animal_classifier_920.keras")
