import cv2
import os

INPUT_DIR = "data/faces"
OUTPUT_DIR = "data/processed"

IMG_SIZE = (128, 128)

os.makedirs(OUTPUT_DIR, exist_ok=True)


def preprocess_image(img):
    # Resize
    img = cv2.resize(img, IMG_SIZE)

    # Convert to grayscale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return img


for category in os.listdir(INPUT_DIR):
    category_path = os.path.join(INPUT_DIR, category)

    if not os.path.isdir(category_path):
        continue

    # create category folder
    save_category_path = os.path.join(OUTPUT_DIR, category)
    os.makedirs(save_category_path, exist_ok=True)

    for img_name in os.listdir(category_path):
        img_path = os.path.join(category_path, img_name)

        img = cv2.imread(img_path)

        if img is None:
            print("Skipping:", img_path)
            continue

        processed_img = preprocess_image(img)

        name, _ = os.path.splitext(img_name)
        name = name.replace(" ", "_").replace("(", "").replace(")", "")

        save_filename = f"{name}.jpg"
        save_path = os.path.join(save_category_path, save_filename)

        cv2.imwrite(save_path, processed_img)
        print("Processed:", save_path)