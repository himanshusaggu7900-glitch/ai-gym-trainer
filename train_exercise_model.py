import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from config import (
    POSTURE_DATASET_DIR,
    EXERCISE_IMAGE_MODEL_PATH,
    EXERCISE_IMAGE_LABELS_PATH,
    TRAINING_HISTORY_PATH
)

##############################
# SETTINGS
##############################

IMG_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS = 25

SEED = 42

##############################
# LOAD DATASET
##############################

train_dataset = tf.keras.utils.image_dataset_from_directory(
    POSTURE_DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    POSTURE_DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names

print("\nDetected Classes:\n")

for i, name in enumerate(class_names):
    print(i, name)

with open(EXERCISE_IMAGE_LABELS_PATH, "w") as f:
    json.dump(class_names, f)

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)

validation_dataset = validation_dataset.prefetch(AUTOTUNE)

##############################
# DATA AUGMENTATION
##############################

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.2),
    layers.RandomContrast(0.2)
])

##############################
# BASE MODEL
##############################

base_model = MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

##############################
# MODEL
##############################

inputs = tf.keras.Input(shape=(224,224,3))

x = data_augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.4)(x)

x = layers.Dense(256, activation="relu")(x)

x = layers.Dropout(0.3)(x)

outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

##############################
# COMPILE
##############################

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

##############################
# CALLBACKS
##############################

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2
    ),

    ModelCheckpoint(
        EXERCISE_IMAGE_MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True
    )
]

##############################
# TRAIN
##############################

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)

##############################
# FINE TUNING
##############################

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history2 = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10,
    callbacks=callbacks
)

##############################
# SAVE MODEL
##############################

model.save(EXERCISE_IMAGE_MODEL_PATH)

history_dict = {}

history_dict.update(history.history)

history_dict.update(history2.history)

with open(TRAINING_HISTORY_PATH,"w") as f:
    json.dump(history_dict,f)

print("\n====================================")
print("MODEL TRAINED SUCCESSFULLY")
print("====================================")
print(EXERCISE_IMAGE_MODEL_PATH)