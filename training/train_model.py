
import os
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models


# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_DIR = PROJECT_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.h5"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42


# -----------------------------------------
# 2. CHECK DATASET
# -----------------------------------------

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR}"
    )

class_folders = [
    folder.name
    for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
]

real_folder = next(
    (
        name for name in class_folders
        if any(word in name.lower()
               for word in ["real", "live", "genuine"])
    ),
    None
)

spoof_folder = next(
    (
        name for name in class_folders
        if any(word in name.lower()
               for word in ["spoof", "fake", "attack"])
    ),
    None
)

if not real_folder or not spoof_folder:
    raise ValueError(
        "Dataset must contain identifiable REAL and SPOOF folders. "
        f"Found: {class_folders}"
    )

# Index 0 = SPOOF
# Index 1 = REAL
CLASS_ORDER = [spoof_folder, real_folder]

print("Dataset:", DATASET_DIR)
print("Class mapping:", {
    spoof_folder: 0,
    real_folder: 1
})


# -----------------------------------------
# 3. TRAINING AUGMENTATION
# -----------------------------------------

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)


# -----------------------------------------
# 4. VALIDATION PREPROCESSING
# -----------------------------------------

# Validation images are only rescaled.
# No augmentation is applied.

validation_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=0.2
)


# -----------------------------------------
# 5. DATA GENERATORS
# -----------------------------------------

train_generator = train_datagen.flow_from_directory(
    str(DATASET_DIR),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    classes=CLASS_ORDER,
    class_mode="binary",
    subset="training",
    seed=SEED,
    shuffle=True
)

validation_generator = validation_datagen.flow_from_directory(
    str(DATASET_DIR),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    classes=CLASS_ORDER,
    class_mode="binary",
    subset="validation",
    seed=SEED,
    shuffle=False
)

print("Training class indices:", train_generator.class_indices)

assert train_generator.class_indices[real_folder] == 1
assert train_generator.class_indices[spoof_folder] == 0


# -----------------------------------------
# 6. MOBILENETV2 BASE MODEL
# -----------------------------------------

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False


# -----------------------------------------
# 7. CLASSIFICATION HEAD
# -----------------------------------------

x = base_model.output

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dense(
    128,
    activation="relu"
)(x)

x = layers.Dropout(0.5)(x)

output = layers.Dense(
    1,
    activation="sigmoid"
)(x)

model = models.Model(
    inputs=base_model.input,
    outputs=output
)


# -----------------------------------------
# 8. MODEL COMPILATION
# -----------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# -----------------------------------------
# 9. MODEL TRAINING
# -----------------------------------------

model.summary()

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS
)


# -----------------------------------------
# 10. SAVE TRAINED MODEL
# -----------------------------------------

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model.save(str(MODEL_PATH))

print("\nTraining completed.")
print("Model saved at:", MODEL_PATH)

print(
    "Final training accuracy:",
    history.history["accuracy"][-1]
)

print(
    "Final validation accuracy:",
    history.history["val_accuracy"][-1]
)
