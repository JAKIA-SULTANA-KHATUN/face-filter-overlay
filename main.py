import cv2
import numpy as np
import pandas as pd

# 1. Load Haar Cascades using OpenCV's built-in data path to avoid file-not-found errors
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# Keep the relative path for your custom nose cascade (or change to cv2.data.haarcascades if needed)
nose_cascade = cv2.CascadeClassifier("./third-party/haarcascade_mcs_nose.xml")

# 2. Load Images
img = cv2.imread('./input.png')
mustache = cv2.imread('./assets/mustache.png', -1)  # -1 loads the Alpha transparency channel
glasses = cv2.imread('./assets/glasses.png', -1)    # -1 loads the Alpha transparency channel

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def overlay_transparent(background, overlay, x, y, target_w, target_h):
    """
    Safely blends a 4-channel PNG overlay onto a 3-channel BGR background image
    at the specified (x, y) coordinates with defensive boundary clipping.
    """
    if target_w <= 0 or target_h <= 0:
        return background

    # Resize overlay
    overlay_resized = cv2.resize(overlay, (target_w, target_h))

    # Get background dimensions
    bg_h, bg_w = background.shape[:2]

    # Calculate overlapping coordinates (prevent index errors outside image boundaries)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(bg_w, x + target_w), min(bg_h, y + target_h)

    # Determine where inside the overlay image to copy from
    ol_x1 = max(0, -x)
    ol_y1 = max(0, -y)
    ol_x2 = ol_x1 + (x2 - x1)
    ol_y2 = ol_y1 + (y2 - y1)

    if x1 >= x2 or y1 >= y2:
        return background

    # Extract the alpha channel mask and normalize to [0, 1]
    alpha = overlay_resized[ol_y1:ol_y2, ol_x1:ol_x2, 3] / 255.0
    alpha_inv = 1.0 - alpha

    # Vectorized blending of BGR channels
    for c in range(0, 3):
        background[y1:y2, x1:x2, c] = (
                alpha * overlay_resized[ol_y1:ol_y2, ol_x1:ol_x2, c] +
                alpha_inv * background[y1:y2, x1:x2, c]
        )
    return background


# 3. Detect Faces
faces = face_cascade.detectMultiScale(gray, 1.3, 5)

for (x, y, w, h) in faces:
    roi_gray = gray[y:y + h, x:x + w]

    # --- GLASSES PROCESSING ---
    eyes = eyes_cascade.detectMultiScale(roi_gray, 1.3, 5)
    el = [list(eye) for eye in eyes]

    if len(el) >= 2:
        # Sort from left to right based on the x-coordinate
        el = sorted(el, key=lambda a: a[0])

        # Calculate exact distance between the outermost edges of the eyes
        ewf = el[-1][0] + el[-1][2] - el[0][0]

        # Calculate width & height of glasses (maintaining aspect ratio)
        glasses_w = int(1.3 * ewf)
        glasses_h = int(glasses_w * (glasses.shape[0] / glasses.shape[1]))

        # Center the glasses relative to the eyes
        gx = x + el[0][0] - int(0.12 * ewf)
        gy = y + min(el[0][1], el[-1][1]) - int(0.2 * glasses_h)

        img = overlay_transparent(img, glasses, gx, gy, glasses_w, glasses_h)

    # --- MUSTACHE PROCESSING ---
    nose = nose_cascade.detectMultiScale(roi_gray, scaleFactor=1.3, minNeighbors=5)
    if len(nose) > 0:
        # Get the largest detected nose
        nx, ny, nw, nh = sorted(nose, key=lambda n: n[2])[-1]

        # Calculate width & height of mustache (maintaining aspect ratio)
        mustache_w = int(1.8 * nw)
        mustache_h = int(mustache_w * (mustache.shape[0] / mustache.shape[1]))

        # Center the mustache horizontally underneath the nose base
        mx = x + nx - int((mustache_w - nw) / 2)
        my = y + ny + int(nh * 0.7)

        img = overlay_transparent(img, mustache, mx, my, mustache_w, mustache_h)

# 4. Display the modified image to visually check your results
cv2.imshow('Modified Image Preview', img)

# 5. Convert final image color space from BGR to RGB (Important for correct CSV scoring)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 6. Flatten into (-1, 3) and Export to CSV [cite: 11]
flattened_img = img_rgb.reshape(-1, 3)
df = pd.DataFrame(flattened_img, columns=['R', 'G', 'B'])
df.to_csv('submission.csv', index=False)

print("Saved out submission.csv successfully with shape:", flattened_img.shape)

cv2.waitKey(0)
cv2.destroyAllWindows()