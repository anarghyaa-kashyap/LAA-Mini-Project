import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import urllib.request

# ─────────────────────────────────────────────
# DOWNLOAD DNN MODEL FILES (runs once)
# ─────────────────────────────────────────────

PROTOTXT_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
MODEL_URL = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

PROTOTXT_PATH = "deploy.prototxt"
MODEL_PATH = "face_model.caffemodel"

def download_models():
    if not os.path.exists(PROTOTXT_PATH):
        print("Downloading model config file...")
        urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_PATH)
        print("  Done.")
    if not os.path.exists(MODEL_PATH):
        print("Downloading face detection model (~2MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("  Done.")

download_models()
net = cv2.dnn.readNetFromCaffe(PROTOTXT_PATH, MODEL_PATH)

# ─────────────────────────────────────────────
# BLUR LEVELS
# These are MULTIPLIERS not fixed sizes.
# Final kernel = face_width * multiplier (must be odd).
# This way blur scales with image resolution automatically.
# ─────────────────────────────────────────────

BLUR_MULTIPLIERS = {
    "light":  0.3,
    "medium": 0.6,
    "heavy":  0.9
}

# ─────────────────────────────────────────────
# CORE FUNCTIONS
# ─────────────────────────────────────────────

def detect_faces(image, confidence_threshold=0.4):
    """
    Detects faces using OpenCV DNN detector.
    Threshold lowered to 0.4 to catch more real-world faces.
    Returns list of (x, y, w, h) bounding boxes.
    """
    h, w = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        cv2.resize(image, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0)
    )

    net.setInput(blob)
    detections = net.forward()

    faces = []
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > confidence_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (x1, y1, x2, y2) = box.astype("int")

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            if x2 > x1 and y2 > y1:
                faces.append((x1, y1, x2 - x1, y2 - y1))

    return faces


def get_kernel_size(face_width, level):
    """
    Calculates blur kernel size based on face width.
    Bigger face in image = bigger kernel needed for visible blur.
    Always returns an odd number (OpenCV requirement).
    """
    raw = int(face_width * BLUR_MULTIPLIERS[level])
    # Must be at least 15 and must be odd
    raw = max(15, raw)
    if raw % 2 == 0:
        raw += 1
    return raw


def blur_faces(image, faces, level="medium"):
    """
    Blurs detected face regions only.
    Kernel size scales with face size so blur is always visible.
    """
    if len(faces) == 0:
        print("  No faces detected.")
        return image

    result = image.copy()

    for (x, y, w, h) in faces:
        face_region = result[y:y+h, x:x+w]
        if face_region.size == 0:
            continue

        kernel_size = get_kernel_size(w, level)
        print(f"  Face at ({x},{y}) size {w}x{h} — kernel: {kernel_size}x{kernel_size}")

        blurred_face = cv2.GaussianBlur(face_region, (kernel_size, kernel_size), 0)
        result[y:y+h, x:x+w] = blurred_face

    return result


# ─────────────────────────────────────────────
# DELIVERABLE 1: Single image
# ─────────────────────────────────────────────

def process_single_image(image_path, level="medium", show=True):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read: {image_path}")
        return

    print(f"\nProcessing: {image_path}")
    faces = detect_faces(image)
    print(f"  Faces found: {len(faces)}")

    blurred = blur_faces(image, faces, level=level)

    base, ext = os.path.splitext(image_path)
    output_path = base + "_blurred" + ext
    cv2.imwrite(output_path, blurred)
    print(f"  Saved: {output_path}")

    if show:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB))
        axes[1].set_title(f"Blurred ({level})")
        axes[1].axis("off")

        plt.suptitle(f"Face Blur System | Faces detected: {len(faces)}", fontsize=13)
        plt.tight_layout()
        plt.show()

    return blurred


# ─────────────────────────────────────────────
# DELIVERABLE 2: Blur level comparison
# ─────────────────────────────────────────────

def show_blur_levels(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read: {image_path}")
        return

    faces = detect_faces(image)
    print(f"Faces found: {len(faces)}")

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    axes[0].axis("off")

    for i, level in enumerate(["light", "medium", "heavy"]):
        blurred = blur_faces(image.copy(), faces, level=level)
        k = get_kernel_size(faces[0][2], level) if faces else "N/A"
        axes[i+1].imshow(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB))
        axes[i+1].set_title(f"{level.capitalize()} blur\n(kernel: {k}x{k})")
        axes[i+1].axis("off")

    plt.suptitle("Blur Intensity Comparison", fontsize=13)
    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
# DELIVERABLE 3: Batch processing
# ─────────────────────────────────────────────

def batch_process(folder_path, level="medium"):
    import time

    supported = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    image_files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(supported)
    ]

    if not image_files:
        print(f"No images found in: {folder_path}")
        return

    output_folder = os.path.join(folder_path, "blurred_output")
    os.makedirs(output_folder, exist_ok=True)

    print(f"\nBatch processing {len(image_files)} images")
    print(f"Blur level: {level}")
    print("-" * 50)

    start_time = time.time()
    total_faces = 0
    processed = 0

    for filename in image_files:
        path = os.path.join(folder_path, filename)
        image = cv2.imread(path)

        if image is None:
            print(f"  Skipped (unreadable): {filename}")
            continue

        faces = detect_faces(image)
        blurred = blur_faces(image, faces, level=level)

        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, blurred)

        total_faces += len(faces)
        processed += 1
        print(f"  [{processed}/{len(image_files)}] {filename} — {len(faces)} face(s) found")

    elapsed = time.time() - start_time

    print("-" * 50)
    print(f"Done. {processed} images processed in {elapsed:.2f} seconds")
    print(f"Total faces blurred: {total_faces}")
    if processed > 0:
        print(f"Average time per image: {elapsed/processed:.2f}s")
    print(f"Output saved to: {output_folder}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":

    print("=" * 50)
    print("  Privacy-Preserving Face Blur System")
    print("=" * 50)
    print()
    print("Choose a mode:")
    print("  1. Process a single image")
    print("  2. Show all 3 blur levels on one image")
    print("  3. Batch process a folder of images")
    print()

    choice = input("Enter 1, 2, or 3: ").strip()

    if choice == "1":
        path = input("Enter image path (e.g. photo.jpg): ").strip()
        level = input("Blur level - light / medium / heavy (default: medium): ").strip() or "medium"
        process_single_image(path, level=level)

    elif choice == "2":
        path = input("Enter image path: ").strip()
        show_blur_levels(path)

    elif choice == "3":
        folder = input("Enter folder path (e.g. ./test_images): ").strip()
        level = input("Blur level - light / medium / heavy (default: medium): ").strip() or "medium"
        batch_process(folder, level=level)

    else:
        print("Invalid choice. Run the script again.")
