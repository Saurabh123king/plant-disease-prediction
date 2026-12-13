import json
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 123

# Load images from the class-named folders under train/.
train_data = keras.utils.image_dataset_from_directory(
    "train",
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)

validation_data = keras.utils.image_dataset_from_directory(
    "train",
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
)

class_names = train_data.class_names
number_of_classes = len(class_names)

with open("class_names.json", "w") as file:
    json.dump(class_names, file, indent=2)

# Light image augmentation helps the model generalize.
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),
])

# Load a pretrained image model. Its weights download on the first run.
base_model = keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False

inputs = keras.Input(shape=(224, 224, 3))
x = data_augmentation(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(number_of_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)

# First train the new classification layer.
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

stop_early = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
)

print("Training the new classifier...")
model.fit(
    train_data,
    validation_data=validation_data,
    epochs=8,
    callbacks=[stop_early],
)

# Fine-tune the top part of MobileNetV2 with a smaller learning rate.
base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep batch normalization layers frozen for steadier fine-tuning.
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

print("Fine-tuning the model...")
model.fit(
    train_data,
    validation_data=validation_data,
    epochs=10,
    callbacks=[stop_early],
)

model.save("model.keras")
print("Saved model.keras and class_names.json")