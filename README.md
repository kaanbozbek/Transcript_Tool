# ARK Transkript Aracı

Whisper-powered batch audio/video transcription tool with a dark-themed GUI.

---

## Requirements

- Python 3.9 – 3.11 (3.12 works but torch wheels may lag)
- Windows 10/11 (for EXE build)
- **ffmpeg** on PATH or placed as `ffmpeg.exe` in the project folder

---

## Installation

```bash
# 1. Create & activate virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # macOS / Linux

# 2. Install dependencies
pip install openai-whisper customtkinter

# 3. Run
python main.py
```

---

## Whisper Model Downloads

The app has a built-in **Model Manager** (top-right button) to download models.
You can also download them manually and place them in:

```
C:\Users\<YOU>\.cache\whisper\
```

| Model  | Size    | Speed  | Quality | Direct Download URL |
|--------|---------|--------|---------|---------------------|
| tiny   | ~75 MB  | ⚡⚡⚡⚡⚡ | ★☆☆☆☆ | https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt |
| base   | ~145 MB | ⚡⚡⚡⚡  | ★★☆☆☆ | https://openaipublic.azureedge.net/main/whisper/models/ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e/base.pt |
| small  | ~466 MB | ⚡⚡⚡   | ★★★☆☆ | https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt |
| medium | ~1.5 GB | ⚡⚡     | ★★★★☆ | https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/medium.pt |
| large  | ~2.9 GB | ⚡       | ★★★★★ | https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v2.pt |

> **Tip:** For Turkish speech, `small` offers a good speed/accuracy balance.
> Use `medium` or `large` for dense technical content or noisy recordings.

---

## Build EXE (Windows)

```bash
pip install pyinstaller

# Optional: place ffmpeg.exe in project root to bundle it
pyinstaller build.spec
```

Output: `dist\ARK_Transkript\ARK_Transkript.exe`

The output is a **folder** (one-dir mode), not a single file — this keeps startup fast.
Zip and distribute the `ARK_Transkript\` folder.

### ffmpeg

- Download from https://ffmpeg.org/download.html (Windows builds)
- Either add to PATH, or place `ffmpeg.exe` in the same folder as the EXE

---

## Features

- **File Queue**: Add individual files or entire folders; remove per-item
- **Model Manager**: Download / check Whisper models; copy direct URLs
- **Language selector**: Turkish, English, German, French, Spanish, Arabic, or Auto-Detect
- **Segment length**: Configurable (default 600s = 10 min)
- **Output formats**: Plain text (.txt), Markdown (.md), SRT subtitles (.srt)
- **Parallel transcription**: auto-scales worker count based on model + CPU
- **Progress + ETA**: real-time bar and countdown
- **Stop/resume**: graceful cancellation at any point

---

## Notes

- Whisper models are CPU-only by default (`fp16=False`). GPU support requires CUDA-enabled PyTorch.
- For GPU: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`
  then remove `fp16=False` from the `transcribe_worker` call in `main.py`.
- Model cache is shared with the Whisper CLI, so if you've used `whisper` from terminal before, models are already there.
