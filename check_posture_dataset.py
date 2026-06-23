import os
from config import POSTURE_DATASET_DIR

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def check_dataset():
    if not os.path.exists(POSTURE_DATASET_DIR):
        print("Dataset folder not found:", POSTURE_DATASET_DIR)
        return

    folders = [
        folder for folder in os.listdir(POSTURE_DATASET_DIR)
        if os.path.isdir(os.path.join(POSTURE_DATASET_DIR, folder))
    ]

    if not folders:
        print("No exercise folders found inside posture_dataset.")
        return

    print("Posture / Exercise Dataset Check")
    print("Dataset path:", POSTURE_DATASET_DIR)
    print("-----------------------------------")

    total_images = 0

    for folder in sorted(folders):
        folder_path = os.path.join(POSTURE_DATASET_DIR, folder)

        images = [
            file for file in os.listdir(folder_path)
            if file.lower().endswith(IMAGE_EXTENSIONS)
        ]

        total_images += len(images)

        print(f"{folder}: {len(images)} images")

    print("-----------------------------------")
    print("Total classes:", len(folders))
    print("Total images:", total_images)

    if total_images == 0:
        print("No images found. Add .jpg/.png/.jpeg images inside exercise folders.")

    print("\nRecommendation:")
    print("Use at least 50 to 100 images per exercise class for better training.")


if __name__ == "__main__":
    check_dataset()