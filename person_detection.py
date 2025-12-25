"""
===========================================================
Detect Images with Exactly Four Persons from Google Drive
===========================================================

Author: Python CV Automation Expert
Experience: 10+ Years
Model: YOLOv8 (Ultralytics)

-----------------------------------------------------------
USAGE:
python detect_four_persons_from_drive.py
-----------------------------------------------------------
"""

# =========================
# Required Installations
# =========================
# pip install ultralytics opencv-python gdown torch torchvision pillow

import os
import shutil
import sys
import cv2
import gdown
from ultralytics import YOLO
from pathlib import Path

# =========================
# Configuration
# =========================
DOWNLOAD_DIR = "downloaded_images"
OUTPUT_DIR = "four_person_detected"
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# =========================
# Google Drive Folder Link
# =========================
DRIVE_FOLDER_LINK = "https://drive.google.com/drive/folders/1elCIw8WZ3ZXyti9wpaBUC_cSN06Vp2WN"

# =========================
# Utility Functions
# =========================

def is_image_file(filename):
    return filename.lower().endswith(SUPPORTED_EXTENSIONS)


def clean_directory(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


# =========================
# Google Drive Download
# =========================

def download_drive_folder(folder_url, output_dir):
    """
    Downloads all files from a public Google Drive folder
    """
    print("[INFO] Downloading images from Google Drive...")
    try:
        gdown.download_folder(
            url=folder_url,
            output=output_dir,
            quiet=False,
            use_cookies=False
        )
    except Exception as e:
        print(f"[ERROR] Failed to download folder: {e}")
        sys.exit(1)


# =========================
# Person Detection Logic
# =========================

def detect_four_persons(model, image_path):
    """
    Returns True if exactly four persons are detected in the image
    """
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[WARNING] Unable to read image: {image_path}")
        return False

    results = model(image, conf=0.4, verbose=False)

    person_count = 0
    for result in results:
        if result.boxes is not None:
            for cls in result.boxes.cls:
                if int(cls.item()) == 0:  # COCO class 0 = person
                    person_count += 1

    return person_count == 4


# =========================
# Main Pipeline
# =========================

def main():
    print(f"[INFO] Using Google Drive folder:\n{DRIVE_FOLDER_LINK}")

    # Prepare directories
    clean_directory(DOWNLOAD_DIR)
    clean_directory(OUTPUT_DIR)

    # Download images
    download_drive_folder(DRIVE_FOLDER_LINK, DOWNLOAD_DIR)

    image_files = [
        Path(root) / file
        for root, _, files in os.walk(DOWNLOAD_DIR)
        for file in files
        if is_image_file(file)
    ]

    if not image_files:
        print("[ERROR] No valid image files found in the Drive folder.")
        sys.exit(1)

    print(f"[INFO] Total images found: {len(image_files)}")

    # Load YOLOv8 model
    print("[INFO] Loading YOLOv8 model...")
    model = YOLO("yolov8n.pt")

    # Process images
    saved_count = 0
    for img_path in image_files:
        try:
            if detect_four_persons(model, img_path):
                shutil.copy(img_path, OUTPUT_DIR)
                saved_count += 1
                print(f"[SAVED] {img_path.name}")
        except Exception as e:
            print(f"[ERROR] Failed processing {img_path.name}: {e}")

    print("\n==============================")
    print("PROCESS COMPLETED")
    print("==============================")
    print(f"Images with exactly 4 persons: {saved_count}")
    print(f"Saved in folder: {OUTPUT_DIR}")


# =========================
# Entry Point
# =========================

if __name__ == "__main__":
    main()
