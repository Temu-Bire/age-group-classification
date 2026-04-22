import cv2
import os

INPUT_DIR = "data/raw"
OUTPUT_DIR = "data/faces"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load Haar Cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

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

        # resize for better detection
        img = cv2.resize(img, (500, 500))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=3
        )

        if len(faces) == 0:
            print("No face:", img_path)
            continue

        for i, (x, y, w, h) in enumerate(faces):
            face = img[y:y+h, x:x+w]

            name, _ = os.path.splitext(img_name)
            name = name.replace(" ", "_").replace("(", "").replace(")", "")

            save_filename = f"{name}_{i}.jpg"
            save_path = os.path.join(save_category_path, save_filename)

            cv2.imwrite(save_path, face)
            print("Saved face:", save_path)