import cv2
import os

# path to your data
DATA_DIR = "data/raw"

# loop through folders
for category in os.listdir(DATA_DIR):
    category_path = os.path.join(DATA_DIR, category)

    for img_name in os.listdir(category_path):
        img_path = os.path.join(category_path, img_name)

        # read image
        img = cv2.imread(img_path)

        if img is None:
            continue
        img = cv2.resize(img, (128, 128))
        # show image
        cv2.imshow("Image", img)
        cv2.waitKey(500)  # show for 0.5 second

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cv2.imshow("Gray Image", gray)
        cv2.waitKey(500)

cv2.destroyAllWindows()