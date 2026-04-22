import cv2
import os

# path to your data
DATA_DIR = "data/raw"
OUTPUT_DIR = "data/processed"

# create output folder if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# loop through folders (child, teen, adult, old)
for category in os.listdir(DATA_DIR):
    category_path = os.path.join(DATA_DIR, category)

    # skip if not a folder
    if not os.path.isdir(category_path):
        continue

    for img_name in os.listdir(category_path):
        img_path = os.path.join(category_path, img_name)

        # read image
        img = cv2.imread(img_path)

        # skip if image not loaded
        if img is None:
            print("Skipping (cannot read):", img_path)
            continue

        # resize image
        img = cv2.resize(img, (128, 128))

        # convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # OPTIONAL: show image (for testing)
        # cv2.imshow("Gray Image", gray)
        # cv2.waitKey(100)

        # clean filename
        name, _ = os.path.splitext(img_name)
        name = name.replace(" ", "_").replace("(", "").replace(")", "")

        # force .jpg format (fixes .jfif issue)
        save_filename = f"{category}_{name}.jpg"
        save_path = os.path.join(OUTPUT_DIR, save_filename)

        # save image
        success = cv2.imwrite(save_path, gray)

        if success:
            print("Saved:", save_path)
        else:
            print("Failed to save:", save_path)
