import sys
import time
import shutil
import cv2
import numpy as np
from config import ASCII_CHARS, GAMMA


def play(source):
    if not sys.stdout.isatty():
        raise RuntimeError('Run this in a real Terminal window.')
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot decode {source}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 120:
        fps = 30
    palette = np.array(list(ASCII_CHARS))
    # Sample contrast once, avoiding per-frame flicker.
    hist = np.zeros(256, dtype=np.int64)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for i in np.linspace(0, max(0, n-1), min(24, max(1,n))).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hist += np.bincount(gray.ravel(), minlength=256)
    cdf = hist.cumsum()
    lo, hi = np.searchsorted(cdf, [cdf[-1]*.03, cdf[-1]*.98]) if cdf[-1] else (0,255)
    if hi <= lo:
        lo, hi = 0,255
    cap.release()
    cap = cv2.VideoCapture(source)
    sys.stdout.write('\x1b[?1049h\x1b[?25l\x1b[40m\x1b[97m\x1b[2J')
    sys.stdout.flush()
    try:
        start = time.monotonic()
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cols, rows = shutil.get_terminal_size()
            h,w = frame.shape[:2]
            ratio = h/w*.5
            nc = max(1,min(cols-1,int((rows-1)/ratio)))
            nr = max(1,int(nc*ratio))
            gray = cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(nc,nr),interpolation=cv2.INTER_AREA)
            idx = (np.clip((gray.astype(float)-lo)/(hi-lo),0,1)**GAMMA*(len(palette)-1)).astype(int)
            left,top = (cols-nc)//2,(rows-nr)//2
            text = '\n'*top+'\n'.join(' '*left+''.join(row) for row in palette[idx])
            sys.stdout.write('\x1b[H'+text+'\x1b[J')
            sys.stdout.flush()
            i += 1
            time.sleep(max(0,start+i/fps-time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        sys.stdout.write('\x1b[0m\x1b[?25h\x1b[?1049l')
        sys.stdout.flush()
