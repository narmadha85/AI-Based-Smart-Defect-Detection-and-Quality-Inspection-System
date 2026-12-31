
import os
import random
import shutil

SOURCE = "dataset"
DESTINATION = os.path.join("dataset", "test")

random.seed(42)

for category in ["defective", "non_defective"]:
    source_folder = os.path.join(SOURCE, category)
    destination_folder = os.path.join(DESTINATION, category)

    os.makedirs(destination_folder, exist_ok=True)

    images = [
        f for f in os.listdir(source_folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ]

    random.shuffle(images)
    selected = images[:5]

    for image in selected:
        shutil.copy2(
            os.path.join(source_folder, image),
            os.path.join(destination_folder, image)
        )

    print(f"{category}: {len(selected)} test images copied")

print("Test dataset preparation completed!")
