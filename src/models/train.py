import os
import numpy as np
import tensorflow as tf

# -------------------------------
# Config
# -------------------------------
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, r"..\..\data\raw\hand_data")   # Folder containing A-Z subfolders with .npy files
BATCH_SIZE = 16
NUM_CLASSES = 26
EPOCHS = 100
print("✅ Config loaded:")
print(f"  Dataset path: {DATASET_PATH}")    
# -------------------------------
# Load file paths and labels
# -------------------------------
file_paths = []
labels = []

# Map letters A-Z to 0-25
label_map = {chr(i + 65): i for i in range(26)}

for label in sorted(os.listdir(DATASET_PATH)):
    label_dir = os.path.join(DATASET_PATH, label)
    if not os.path.isdir(label_dir):
        continue

    for file in os.listdir(label_dir):
        if file.endswith(".npy"):
            file_paths.append(os.path.join(label_dir, file))
            labels.append(label_map[label])

file_paths = tf.constant(file_paths)
labels = tf.constant(labels)

# -------------------------------
# Function to load .npy file
# -------------------------------
def load_npy(path, label):
    def _load(path_str):
        return np.load(path_str.decode("utf-8")).astype(np.float32)

    data = tf.numpy_function(_load, [path], tf.float32)
    data.set_shape((63,))  # Ensure consistent shape
    return data, label

# -------------------------------
# Create Dataset
# -------------------------------
dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))
dataset = dataset.map(load_npy, num_parallel_calls=tf.data.AUTOTUNE)

# Shuffle dataset
dataset = dataset.shuffle(buffer_size=1000, reshuffle_each_iteration=False)

# -------------------------------
# Split into training and validation
# -------------------------------
total_samples = len(file_paths)
train_size = int(0.8 * total_samples)

train_ds = dataset.take(train_size).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds = dataset.skip(train_size).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# -------------------------------
# Verify shapes
# -------------------------------
for X_batch, y_batch in train_ds.take(1):
    print("X batch shape:", X_batch.shape)  # (BATCH_SIZE, 63)
    print("y batch shape:", y_batch.shape)  # (BATCH_SIZE,)

# -------------------------------
# Build Model
# -------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(63,)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------
# Train Model
# -------------------------------
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=1)

# -------------------------------
# Save Model
# -------------------------------
MODEL_SAVE_PATH = os.path.join(SCRIPT_DIR, r"..\..\models\hand_gesture_model_5.h5")
model.save(MODEL_SAVE_PATH)
print("Model saved as " + MODEL_SAVE_PATH)
