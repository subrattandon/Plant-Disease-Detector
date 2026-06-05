import tensorflow as tf
import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(BASE_DIR, "train")
BACKEND_DIR = os.path.join(BASE_DIR, "backend")
OUT_PATH = os.path.join(BACKEND_DIR, "plant_disease_model.onnx")

BATCH_SIZE = 32
IMG_SIZE = (128, 128)
EPOCHS = 8

print("Loading training data...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, labels='inferred', label_mode='categorical',
    image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=True, seed=42
)
class_names = train_ds.class_names
num_classes = len(class_names)
print(f"{num_classes} classes found")

with open(os.path.join(BACKEND_DIR, "class_names.txt"), "w") as f:
    for name in class_names:
        f.write(name + "\n")

train_ds = train_ds.cache().shuffle(500).prefetch(tf.data.AUTOTUNE)

print("Building lightweight CNN...")
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),
    tf.keras.layers.Rescaling(1./255),
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(128, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes, activation='softmax'),
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print(f"Training for {EPOCHS} epochs...")
model.fit(train_ds, epochs=EPOCHS, verbose=1)

acc = model.evaluate(train_ds, verbose=0)[1]
print(f"Accuracy: {acc*100:.1f}%")

print("Converting to ONNX...")
import tf2onnx
spec = (tf.TensorSpec((None, 128, 128, 3), tf.float32, name="input"),)
tf2onnx.convert.from_keras(model, input_signature=spec, opset=13, output_path=OUT_PATH)

print(f"Saved: {OUT_PATH} ({os.path.getsize(OUT_PATH)/(1024*1024):.1f} MB)")
print("DONE")
