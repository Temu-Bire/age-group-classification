import os
import shutil

import cv2
import numpy as np

INPUT_DIR = "data/faces"
OUTPUT_DIR = "data/processed"

IMG_SIZE = (128, 128)
APPLY_GAMMA = True

os.makedirs(OUTPUT_DIR, exist_ok=True)


def sanitize_filename(name):
    return name.replace(" ", "_").replace("(", "").replace(")", "")


def auto_gamma_correct(img_bgr, target_luma=130):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = max(gray.mean(), 1.0)
    gamma = np.log(target_luma / 255.0) / np.log(mean_luma / 255.0)
    gamma = float(np.clip(gamma, 0.6, 1.8))
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in np.arange(256)]).astype(
        "uint8"
    )
    return cv2.LUT(img_bgr, lut)


def apply_clahe_on_luminance(img_bgr):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def preprocess_image(img):
    # Normalize lighting before resize for better age-texture consistency.
    if APPLY_GAMMA:
        img = auto_gamma_correct(img)

    img = apply_clahe_on_luminance(img)

    # Resize with area interpolation for stable downsampling.
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)

    return img


def write_npy_mirror(image_uint8, npy_path):
    image_float = image_uint8.astype(np.float32) / 255.0
    np.save(npy_path, image_float)


if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

stats = {"processed": 0, "saved": 0, "skipped": 0}

for category in os.listdir(INPUT_DIR):
    category_path = os.path.join(INPUT_DIR, category)

    if not os.path.isdir(category_path):
        continue

    # create category folder
    save_category_path = os.path.join(OUTPUT_DIR, category)
    os.makedirs(save_category_path, exist_ok=True)

    for img_name in os.listdir(category_path):
        stats["processed"] += 1
        img_path = os.path.join(category_path, img_name)

        img = cv2.imread(img_path)

        if img is None:
            stats["skipped"] += 1
            print("Skipping:", img_path)
            continue

        processed_img = preprocess_image(img)

        name, _ = os.path.splitext(img_name)
        name = sanitize_filename(name)

        # Save lossless image for training ingestion.
        save_filename = f"{name}.png"
        save_path = os.path.join(save_category_path, save_filename)

        cv2.imwrite(save_path, processed_img)
        write_npy_mirror(processed_img, os.path.join(save_category_path, f"{name}.npy"))
        stats["saved"] += 1
        print("Processed:", save_path)

print("\nPreprocessing summary:")
for key, value in stats.items():
    print(f"{key}: {value}")