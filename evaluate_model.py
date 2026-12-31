
import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

MODEL_PATH = "model/defect_model.keras"
TEST_DIR = "dataset/test"

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Read actual class order from training
with open("model/class_names.txt", "r") as file:
    class_names = [line.strip() for line in file if line.strip()]

print("Classes:", class_names)
print("Input shape:", model.input_shape)

y_true = []
y_pred = []

for label, category in enumerate(class_names):

    folder = os.path.join(TEST_DIR, category)

    if not os.path.isdir(folder):
        print("Missing folder:", folder)
        continue

    for filename in os.listdir(folder):

        path = os.path.join(folder, filename)

        try:
            image = tf.keras.utils.load_img(
                path,
                target_size=(128, 128)
            )

            image_array = tf.keras.utils.img_to_array(image)
            image_array = np.expand_dims(image_array, axis=0)

            # Model has Rescaling(1./255) inside it
            prediction = model.predict(image_array, verbose=0)[0][0]

            predicted_label = int(prediction >= 0.5)

            y_true.append(label)
            y_pred.append(predicted_label)

            print(
                filename,
                "Actual:", category,
                "Predicted:", class_names[predicted_label]
            )

        except Exception as error:
            print("Skipped:", filename, error)

if len(y_true) == 0:
    print("No images were evaluated. Check test folders.")
    raise SystemExit

print("\n===== MODEL PERFORMANCE =====")

print("Total images:", len(y_true))

print("Accuracy:",
      round(accuracy_score(y_true, y_pred) * 100, 2), "%")

print("Precision:",
      round(precision_score(y_true, y_pred, zero_division=0) * 100, 2), "%")

print("Recall:",
      round(recall_score(y_true, y_pred, zero_division=0) * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=class_names,
    zero_division=0
))
