# ASCII video player for Mac
Use Python 3.12 for broad dependency compatibility.

    brew install python@3.12 ffmpeg
    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

Run `python main.py --terminal` for actual Terminal playback (fullscreen Terminal with Control-Command-F; stop with Control-C). Paste an original video path or supported URL. Enter alone generates the eyes demo. Terminal mode is silent and plays once.

Run `python main.py` for the original fullscreen Pygame aesthetic with particle intro and looping video. F toggles fullscreen, Q exits, Space pauses, R replays intro. Optional background music: assets/music.mp3. Original video audio is not played. URL downloads require supported accessible media and FFmpeg. Use only media you have permission to download.
