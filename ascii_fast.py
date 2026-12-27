import cv2
import hashlib
import numpy as np
import sys
import time
import shutil
import os
from PIL import Image
from rembg import remove, new_session

CHARS = np.array(list(" .,:;ox%#@"))

path = os.path.expanduser(sys.argv[1])
cap = cv2.VideoCapture(path)

if not cap.isOpened():
    sys.exit("Cannot open video: " + path)

fps = cap.get(cv2.CAP_PROP_FPS)
if not np.isfinite(fps) or fps <= 0:
    fps = 30


stat = os.stat(path)
key = hashlib.sha256(
    f"{os.path.realpath(path)}:{stat.st_size}:{stat.st_mtime_ns}".encode()
).hexdigest()[:20]

os.makedirs(".ascii_cache", exist_ok=True)
cache_path = f".ascii_cache/{key}.npz"

if os.path.exists(cache_path):
    print("Loading cached animation...")
    with np.load(cache_path, allow_pickle=False) as data:
        frames = data["frames"]
        fps = float(data["fps"])
    cap.release()
else:
    print("Loading AI background removal model...")
    session = new_session("u2netp")

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    frames = []

    print("Processing video. Please wait...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        scale = min(1.0, 640 / max(h, w))

        frame = cv2.resize(
            frame,
            (max(1, int(w * scale)),
             max(1, int(h * scale)))
        )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mask = remove(
            Image.fromarray(rgb),
            session=session,
            only_mask=True
        )

        alpha = np.asarray(mask).astype(np.float32) / 255

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = clahe.apply(gray)

        blur = cv2.GaussianBlur(gray, (0, 0), 0.8)
        gray = cv2.addWeighted(gray, 1.4, blur, -0.4, 0)

        light = gray.astype(np.float32) / 255
        light = np.power(light, 0.60)

        alpha = np.clip((alpha - 0.15) / 0.85, 0, 1)
        light *= alpha

        frames.append((light * 255).astype(np.uint8))

        print(f"\rProcessed {len(frames)} frames", end="", flush=True)

    cap.release()

    if not frames:
        sys.exit("\nNo video frames found.")

    print("\nProcessing complete!")


    np.savez_compressed(
        cache_path,
        frames=np.stack(frames),
        fps=fps
    )
    print("Animation cached successfully!")

tw, th = shutil.get_terminal_size()
h, w = frames[0].shape

cols = max(1, min(tw - 2, 400))
rows = max(1, int(cols * h / w * 0.5))

if rows > th - 2:
    rows = max(1, th - 2)
    cols = max(1, int(rows * w / h / 0.5))

left = max(0, (tw - cols) // 2)
top = max(0, (th - rows) // 2)

rendered = []

for frame in frames:
    small = cv2.resize(
        frame, (cols, rows),
        interpolation=cv2.INTER_AREA
    )

    indices = (
        small.astype(np.float32) / 255
        * (len(CHARS) - 1)
    ).astype(int)

    lines = [
        " " * left + "".join(row)
        for row in CHARS[indices]
    ]

    rendered.append(
        "\n" * top + "\n".join(lines)
    )

sys.stdout.write(
    "\033[?1049h\033[2J\033[?25l"
    "\033[97m\033[40m"
)
sys.stdout.flush()

try:
    deadline = time.monotonic()

    while True:
        for output in rendered:
            sys.stdout.write("\033[H" + output + "\033[J")
            sys.stdout.flush()

            deadline += 1 / fps
            time.sleep(max(0, deadline - time.monotonic()))

except KeyboardInterrupt:
    pass

finally:
    sys.stdout.write("\033[0m\033[?25h\033[?1049l")
    sys.stdout.flush()
