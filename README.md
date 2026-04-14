# Face Blur System

Built this for a project — basically it detects faces in images and blurs them out. Useful for stuff like anonymizing photos before posting them or processing a bunch of images at once.

---

## What it does

- Detects faces in any photo (works on real world pics, not just clean studio shots)
- Blurs only the face, background stays the same
- 3 blur levels you can choose from: light, medium, heavy
- Can process a whole folder of images in one go

---

## Libraries used

- OpenCV — for face detection and applying the blur
- NumPy — image is just a matrix of pixels under the hood, NumPy handles that
- Matplotlib — for showing the before/after comparison

---

## How to run it

Install the dependencies first:

```
pip install opencv-python numpy matplotlib
```

Then just run:

```
python face_blur.py
```

First time you run it, it downloads a small face detection model (~2MB) automatically. After that it works offline.

You'll get 3 options:
1. Process a single image
2. See all 3 blur levels side by side on one image
3. Batch process a whole folder

---

## How the detection actually works

The first version used Haar cascades (old OpenCV method) but it kept missing faces in normal photos. Switched to OpenCV's DNN face detector which is way more reliable on real world images.

One thing I ran into — on high resolution images the blur was barely visible because the kernel size was fixed. Fixed this by making the kernel scale with the face size, so a bigger face gets a bigger kernel and the blur always looks right.

---

## Folder structure

```
face-blur-system/
├── face_blur.py
├── README.md
├── requirements.txt
└── test_images/         # put your images here
    └── blurred_output/  # processed images saved here
```
