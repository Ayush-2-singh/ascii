import cv2
import numpy as np
import os
import sys
import time
import shutil

CHARS = np.array(list(" .,:;irsXA253hMHGS#9B&@"))

path = sys.argv[1] if len(sys.argv) > 1 else input("Video path: ")
path = os.path.expanduser(path.strip().strip("'\""))

cap = cv2.VideoCapture(path)

if not cap.isOpened():
    sys.exit("Cannot open video: " + path)

fps = cap.get(cv2.CAP_PROP_FPS)
if not np.isfinite(fps) or fps <= 0:
    fps = 30

clahe = cv2.createCLAHE(
    clipLimit=1.8,
    tileGridSize=(8, 8)
)

sys.stdout.write(
    "\033[?1049h\033[2J\033[?25l"
    "\033[38;2;255;255;255m"
    "\033[48;2;0;0;0m"
)
sys.stdout.flush()

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)
box = None

try:
    deadline = time.monotonic()

    while True:
        ret, frame = cap.read()

        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                break
            deadline = time.monotonic()

        preview = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(
            preview, 1.15, 5, minSize=(80, 80)
        )

        if len(faces):
            target = np.array(max(
                faces, key=lambda f: f[2] * f[3]
            ), dtype=float)
            box = target if box is None else (
                box * 0.85 + target * 0.15
            )

        if box is not None:
            x, y, fw, fh = box.astype(int)
            yy, xx = np.ogrid[
                :frame.shape[0], :frame.shape[1]
            ]
            d = (
                ((xx - x - fw/2)/(fw*0.85))**2 +
                ((yy - y - fh/2)/(fh*1.05))**2
            )
            mask = np.clip((1.5-d)/0.65, 0, 1)
            frame = (
                frame * mask[..., None]
            ).astype(np.uint8)

            frame = frame[
                max(0, y-fh//2):y+fh+fh//2,
                max(0, x-fw//2):x+fw+fw//2
            ]

        tw, th = shutil.get_terminal_size()
        h, w = frame.shape[:2]

        cols = min(tw - 2, 400)
        rows = max(1, int(cols * h / w * 0.5))

        if rows > th - 2:
            rows = max(1, th - 2)
            cols = max(1, int(rows * w / h / 0.5))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        original = gray.copy()
        gray = clahe.apply(gray)
        gray[original < 12] = 0
        gray = cv2.bilateralFilter(gray, 5, 35, 35)

        gray = cv2.resize(
            gray, (cols, rows),
            interpolation=cv2.INTER_AREA
        )

        blur = cv2.GaussianBlur(gray, (0, 0), 0.7)
        gray = cv2.addWeighted(gray, 1.6, blur, -0.6, 0)

        normalized = gray.astype(np.float32) / 255.0
        normalized = np.clip((normalized - 0.18) / 0.82, 0, 1)
        normalized = np.power(normalized, 0.85)

        indices = np.clip(
            normalized * (len(CHARS) - 1),
            0, len(CHARS) - 1
        ).astype(np.int32)

        left = max(0, (tw - cols) // 2)
        top = max(0, (th - rows) // 2)

        lines = [" " * left + "".join(row)
                 for row in CHARS[indices]]

        output = "\n" * top + "\n".join(lines)

        sys.stdout.write("\033[H" + output + "\033[J")
        sys.stdout.flush()

        deadline += 1.0 / fps
        delay = deadline - time.monotonic()

        if delay > 0:
            time.sleep(delay)
        elif delay < -0.5:
            deadline = time.monotonic()

except KeyboardInterrupt:
    pass

finally:
    cap.release()
    sys.stdout.write("\033[0m\033[?25h\033[?1049l")
    sys.stdout.flush()
