import os

import cv2

INPUT_DIR = "data/raw"
OUTPUT_DIR = "data/faces"

# Detection and quality controls
MAX_DETECT_SIDE = 900
FACE_MARGIN_RATIO = 0.25
MIN_FACE_SIZE = 60
MIN_BLUR_VARIANCE = 80.0
MIN_BRIGHTNESS = 35
MAX_BRIGHTNESS = 225

os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_face_cascade():
    local_cascade = os.path.join("data", "haarcascade_frontalface_default.xml")
    if os.path.exists(local_cascade):
        cascade = cv2.CascadeClassifier(local_cascade)
    else:
        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # pyright: ignore[reportAttributeAccessIssue]
        )
    if cascade.empty():
        raise RuntimeError("Failed to load Haar cascade face detector.")
    return cascade


def resize_for_detection(img, max_side=MAX_DETECT_SIDE):
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img, 1.0
    scale = max_side / float(longest)
    new_size = (int(w * scale), int(h * scale))
    resized = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    return resized, scale


def pick_largest_face(faces):
    if len(faces) == 0:
        return None
    return max(faces, key=lambda box: box[2] * box[3])


def expand_bbox(x, y, w, h, img_w, img_h, margin_ratio=FACE_MARGIN_RATIO):
    mx = int(w * margin_ratio)
    my = int(h * margin_ratio)
    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(img_w, x + w + mx)
    y2 = min(img_h, y + h + my)
    return x1, y1, x2, y2


def is_valid_face(face_bgr):
    if face_bgr.size == 0:
        return False, "empty_crop"
    h, w = face_bgr.shape[:2]
    if min(h, w) < MIN_FACE_SIZE:
        return False, "small_face"

    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    blur_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_var < MIN_BLUR_VARIANCE:
        return False, "blurred_face"

    brightness = gray.mean()
    if brightness < MIN_BRIGHTNESS or brightness > MAX_BRIGHTNESS:
        return False, "bad_exposure"

    return True, "ok"


def sanitize_filename(name):
    return name.replace(" ", "_").replace("(", "").replace(")", "")


def main():
    face_cascade = load_face_cascade()
    stats = {
        "processed": 0,
        "saved": 0,
        "no_face": 0,
        "small_face": 0,
        "blurred_face": 0,
        "bad_exposure": 0,
        "empty_crop": 0,
    }

    for category in os.listdir(INPUT_DIR):
        category_path = os.path.join(INPUT_DIR, category)
        if not os.path.isdir(category_path):
            continue

        save_category_path = os.path.join(OUTPUT_DIR, category)
        os.makedirs(save_category_path, exist_ok=True)

        for img_name in os.listdir(category_path):
            stats["processed"] += 1
            img_path = os.path.join(category_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print("Skipping:", img_path)
                continue

            detect_img, scale = resize_for_detection(img)
            gray = cv2.cvtColor(detect_img, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(40, 40),
            )

            face_box = pick_largest_face(faces)
            if face_box is None:
                stats["no_face"] += 1
                print("No face:", img_path)
                continue

            x, y, w, h = face_box
            if scale != 1.0:
                inv = 1.0 / scale
                x, y, w, h = [int(v * inv) for v in (x, y, w, h)]

            ih, iw = img.shape[:2]
            x1, y1, x2, y2 = expand_bbox(x, y, w, h, iw, ih)
            face = img[y1:y2, x1:x2]

            is_ok, reason = is_valid_face(face)
            if not is_ok:
                stats[reason] += 1
                print(f"Rejected ({reason}):", img_path)
                continue

            name, _ = os.path.splitext(img_name)
            name = sanitize_filename(name)
            save_filename = f"{name}.jpg"
            save_path = os.path.join(save_category_path, save_filename)
            cv2.imwrite(save_path, face)
            stats["saved"] += 1
            print("Saved face:", save_path)

    print("\nFace extraction summary:")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()