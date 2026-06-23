# build.spec — PyInstaller build config for ARK Transkript Aracı
# ────────────────────────────────────────────────────────────────
# Usage:
#   pip install pyinstaller openai-whisper customtkinter
#   pyinstaller build.spec
#
# Place ffmpeg.exe in the same directory as main.py before building.
# The output EXE will be in dist/ARK_Transkript/

import os
import sys
from PyInstaller.utils.hooks import collect_data_files, collect_all

block_cipher = None

# ── Collect customtkinter assets ──────────────────────────────────────────────
ctk_datas, ctk_binaries, ctk_hiddenimports = collect_all('customtkinter')

# ── Collect whisper assets (mel_filters, vocab, etc.) ────────────────────────
whisper_datas = collect_data_files('whisper')

# ── Optional: bundle ffmpeg.exe if present in project root ──────────────────
ffmpeg_binaries = []
if os.path.exists('ffmpeg.exe'):
    ffmpeg_binaries = [('ffmpeg.exe', '.')]

# ── Bundle app icon files (referenced at runtime via resource_path) ──────────
icon_datas = []
for f in ('icon.ico', 'icon.png'):
    if os.path.exists(f):
        icon_datas.append((f, '.'))

# ── Bundle pre-downloaded Whisper model(s) so the app works offline ──────────
model_datas = []
if os.path.isdir('models'):
    for f in os.listdir('models'):
        if f.endswith('.pt'):
            model_datas.append((os.path.join('models', f), 'models'))

a = Analysis(
    ['main.py'],
    pathex=['.'],
    binaries=ctk_binaries + ffmpeg_binaries,
    datas=ctk_datas + whisper_datas + icon_datas + model_datas,
    hiddenimports=ctk_hiddenimports + [
        'whisper',
        'whisper.audio',
        'whisper.decoding',
        'whisper.model',
        'whisper.normalizers',
        'whisper.tokenizer',
        'whisper.transcribe',
        'whisper.utils',
        'torch',
        'torchaudio',
        'tiktoken',
        'tiktoken_ext',
        'tiktoken_ext.openai_public',
        'numpy',
        'scipy',
        'scipy.signal',
        'scipy.fft',
        'soundfile',
        'numba',
        'llvmlite',
        'multiprocessing',
        'multiprocessing.pool',
        'multiprocessing.managers',
        'urllib.request',
        'hashlib',
        'unicodedata',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'pandas', 'jupyter', 'IPython'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Transcription Tool',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,          # No console window; set True for debugging
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='icon.ico',
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='Transcription Tool',
)
