import os
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "data.pickle")
model_path = os.path.join(BASE_DIR, "model.p")

print("Loading data...")
if not os.path.exists(data_path):
    raise FileNotFoundError(
        f"Dataset '{data_path}' not found. Please provide data.pickle to train the model."
    )

with open(data_path, "rb") as f:
    data_dict = pickle.load(f)

# Preprocess data to ensure consistent shape
print("Preprocessing data...")
max_len = max(len(sample) for sample in data_dict["data"])

data = []
labels = []

for i, sample in enumerate(tqdm(data_dict["data"], desc="Preprocessing")):
    if len(sample) > 0:  # Only include samples that have data
        padded_sample = sample + [0] * (max_len - len(sample))  # Pad with zeros
        data.append(padded_sample)
        labels.append(data_dict["labels"][i])

data = np.array(data)
labels = np.array(labels)

print(f"Data shape: {data.shape}")
print(f"Labels shape: {labels.shape}")

# Split data
print("Splitting data...")
x_train, x_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, shuffle=True, stratify=labels
)

# Initialize and train model
print("Training model...")
model = RandomForestClassifier()
with tqdm(
    total=100,
    desc="Training Progress",
    bar_format="{l_bar}{bar} [ time left: {remaining} ]",
) as pbar:
    for i in range(100):
        model.fit(
            x_train[: (i + 1) * len(x_train) // 100],
            y_train[: (i + 1) * len(y_train) // 100],
        )
        pbar.update(1)

# Make predictions
print("Making predictions...")
y_predict = model.predict(x_test)

# Calculate accuracy
score = accuracy_score(y_predict, y_test)
print(f"{score * 100:.2f}% of samples were classified correctly!")

# Save model
print("Saving model...")
with open(model_path, "wb") as f:
    pickle.dump({"model": model}, f)

print(f"Model saved successfully to {model_path}!")
