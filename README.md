# Face Filter Overlay

Detects a face, its eyes and its nose in a still image, then blends
transparent PNG glasses and a mustache onto them at the right size and
position — the Snapchat-filter trick, done with Haar cascades and manual
alpha compositing rather than a library.

Built while working through the Coding Club India machine learning course.

## How it works

`main.py` runs three cascades in sequence: a frontal-face cascade from
OpenCV, then an eye-pair cascade and a nose cascade applied inside the face
region. Each overlay is scaled to the feature it belongs to and composited
with `overlay_transparent()`, which blends a 4-channel PNG onto the
3-channel frame:

```
out = alpha * overlay + (1 - alpha) * background
```

The function clips the overlay against the frame bounds first, so a
feature detected near an edge cannot write outside the image.

Finally the result is flattened to RGBA rows and written to `submission.csv`.

## Running it

```bash
pip install opencv-python numpy pandas
# put the photo you want to decorate at ./input.png
python main.py
```

Outputs the composited image and `submission.csv`.

## Attribution

`third-party/` holds Haar cascade XMLs for the nose and eye pair that are
**not my work** — they are the widely circulated community cascades, kept
here only so the script runs out of the box. The face cascade comes from
OpenCV itself via `cv2.data.haarcascades`.

`assets/mustache.png` and `assets/glasses.png` are the overlay images from
the course assignment.

The sample photographs the assignment supplied are not redistributed here;
supply your own `input.png`.
