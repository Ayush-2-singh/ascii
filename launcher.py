import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def launch(gui):
    parser = argparse.ArgumentParser()
    parser.add_argument('source', nargs='?')
    parser.add_argument('--terminal', action='store_true')
    args = parser.parse_args()
    source = args.source if args.source is not None else input('Video URL or path (Enter for eyes demo): ')
    source = source.strip().strip('\"\'').replace('\\ ', ' ')
    with tempfile.TemporaryDirectory() as tmp:
        if source.startswith(('https://', 'http://')):
            source = subprocess.check_output([sys.executable, '-m', 'yt_dlp', '--no-playlist', '-f', 'bv*+ba/b', '--merge-output-format', 'mp4', '-o', str(Path(tmp)/'video.%(ext)s'), '--print', 'after_move:filepath', source], text=True).strip()
        elif source:
            source = os.path.expanduser(source)
            if not os.path.isfile(source):
                parser.error(f'File not found: {source}')
        else:
            from config import VIDEO_PATH
            from generate_demo_eyes import generate_demo_video
            source = VIDEO_PATH
            if not os.path.isfile(source):
                generate_demo_video(source)
        if args.terminal:
            from terminal_player import play
            play(source)
        else:
            gui(source)
