"""
ARK Transkript Aracı  —  Enhanced Whisper GUI
==============================================
Requirements:
    pip install openai-whisper customtkinter pillow
    ffmpeg must be on PATH (or bundled with PyInstaller)

Build exe:
    pyinstaller build.spec
"""

import customtkinter as ctk
from tkinter import filedialog, messagebox
import subprocess
import os
import threading
import re
import sys
import unicodedata
import time
import multiprocessing as mp
import hashlib
import urllib.request
import json

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

MEDIA_EXTENSIONS = (".mp4", ".mkv", ".avi", ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm")

WHISPER_MODELS = {
    "tiny":   {"size": "~75 MB",  "speed": "⚡⚡⚡⚡⚡", "quality": "★☆☆☆☆", "url": "https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/tiny.pt"},
    "base":   {"size": "~145 MB", "speed": "⚡⚡⚡⚡",  "quality": "★★☆☆☆", "url": "https://openaipublic.azureedge.net/main/whisper/models/ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e/base.pt"},
    "small":  {"size": "~466 MB", "speed": "⚡⚡⚡",   "quality": "★★★☆☆", "url": "https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/small.pt"},
    "medium": {"size": "~1.5 GB", "speed": "⚡⚡",    "quality": "★★★★☆", "url": "https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/medium.pt"},
    "large":  {"size": "~2.9 GB", "speed": "⚡",      "quality": "★★★★★", "url": "https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/large-v2.pt"},
}

WHISPER_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "whisper")

SUPPORTED_LANGUAGES = {
    "Turkish": "tr",
    "English": "en",
    "German":  "de",
    "French":  "fr",
    "Spanish": "es",
    "Arabic":  "ar",
    "Auto Detect": None,
}

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def sanitize_filename(name: str) -> str:
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    name = name.replace(" ", "_")
    name = re.sub(r"[^a-zA-Z0-9_-]", "", name)
    return name or "output"


def get_worker_count(model_name: str) -> int:
    cpu = mp.cpu_count()
    if model_name == "large":
        return 1
    if model_name == "medium":
        return min(2, cpu)
    return min(max(1, cpu - 1), 4)


def bundled_model_path(model_name: str):
    """Return path to a model shipped inside the app bundle, or None."""
    p = os.path.join(resource_path("models"), f"{model_name}.pt")
    return p if os.path.exists(p) else None


def model_is_cached(model_name: str) -> bool:
    """True if the model is available — either bundled with the app or in cache."""
    if bundled_model_path(model_name):
        return True
    if not os.path.exists(WHISPER_CACHE_DIR):
        return False
    for f in os.listdir(WHISPER_CACHE_DIR):
        if f.startswith(model_name) and f.endswith(".pt"):
            return True
    return False


def transcribe_worker(args):
    file_path, model_name, language = args
    if not WHISPER_AVAILABLE:
        return file_path, "[ERROR] openai-whisper not installed"
    add_ffmpeg_to_path()
    bundled = bundled_model_path(model_name)
    if bundled:
        model = whisper.load_model(model_name, download_root=os.path.dirname(bundled))
    else:
        model = whisper.load_model(model_name)
    kwargs = {"fp16": False}
    if language:
        kwargs["language"] = language
    result = model.transcribe(file_path, **kwargs)
    return file_path, result["text"]


def resource_path(relative: str) -> str:
    """Resolve a bundled resource in dev and in a PyInstaller build."""
    base = getattr(sys, "_MEIPASS", None)
    if base:
        bundled = os.path.join(base, relative)
        if os.path.exists(bundled):
            return bundled
    if getattr(sys, "frozen", False):
        exe_dir = os.path.dirname(sys.executable)
    else:
        exe_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(exe_dir, relative)


def get_ffmpeg_path():
    """Return path to ffmpeg: bundled copy first, then system PATH, else None."""
    import shutil
    bundled = resource_path("ffmpeg.exe")
    if os.path.exists(bundled):
        return bundled
    return shutil.which("ffmpeg")


def add_ffmpeg_to_path():
    """Make the bundled ffmpeg discoverable by libraries (e.g. whisper) that
    invoke a bare 'ffmpeg' command. Runs in the main process and, because it is
    called at module import, in every spawned worker process too."""
    ff = get_ffmpeg_path()
    if ff:
        d = os.path.dirname(ff)
        if d and d not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


add_ffmpeg_to_path()


# ─────────────────────────────────────────────────────────────────────────────
# Model Manager Dialog
# ─────────────────────────────────────────────────────────────────────────────

class ModelManagerDialog(ctk.CTkToplevel):
    def __init__(self, parent, on_change=None):
        super().__init__(parent)
        self.on_change = on_change
        self.title("Whisper Model Manager")
        self.geometry("820x560")
        self.resizable(False, False)
        self.grab_set()
        try:
            self.after(250, lambda: self.iconbitmap(resource_path("icon.ico")))
        except Exception:
            pass
        self.protocol("WM_DELETE_WINDOW", self._close)

        self._build_ui()
        self._refresh_status()

    def _close(self):
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                pass
        self.destroy()

    def _build_ui(self):
        ctk.CTkLabel(
            self,
            text="Whisper Model Manager",
            font=ctk.CTkFont("Segoe UI", 18, "bold"),
            text_color="#22c55e"
        ).pack(pady=(18, 4))

        ctk.CTkLabel(
            self,
            text="Models are stored in ~/.cache/whisper\nYou can also manually copy .pt files there.",
            font=ctk.CTkFont("Segoe UI", 11),
            text_color="#94a3b8"
        ).pack(pady=(0, 12))

        self.rows = {}
        table = ctk.CTkScrollableFrame(self, height=340)
        table.pack(fill="x", padx=20, pady=0)

        headers = ["Model", "Size", "Speed", "Quality", "Status", "Action"]
        widths   = [70, 80, 100, 100, 80, 180]
        for col, (h, w) in enumerate(zip(headers, widths)):
            ctk.CTkLabel(
                table,
                text=h,
                font=ctk.CTkFont("Segoe UI", 11, "bold"),
                text_color="#64748b",
                width=w,
                anchor="w"
            ).grid(row=0, column=col, padx=4, pady=(0, 6), sticky="w")

        for row_idx, (name, info) in enumerate(WHISPER_MODELS.items(), start=1):
            ctk.CTkLabel(table, text=name.upper(), font=ctk.CTkFont("Consolas", 12, "bold"),
                         width=80, anchor="w").grid(row=row_idx, column=0, padx=4, pady=4, sticky="w")
            ctk.CTkLabel(table, text=info["size"],  font=ctk.CTkFont("Segoe UI", 11),
                         width=80, anchor="w", text_color="#94a3b8").grid(row=row_idx, column=1, padx=4, sticky="w")
            ctk.CTkLabel(table, text=info["speed"], font=ctk.CTkFont("Segoe UI", 11),
                         width=110, anchor="w").grid(row=row_idx, column=2, padx=4, sticky="w")
            ctk.CTkLabel(table, text=info["quality"], font=ctk.CTkFont("Segoe UI", 11),
                         width=110, anchor="w").grid(row=row_idx, column=3, padx=4, sticky="w")

            status_lbl = ctk.CTkLabel(table, text="...", font=ctk.CTkFont("Segoe UI", 11),
                                      width=80, anchor="w")
            status_lbl.grid(row=row_idx, column=4, padx=4, sticky="w")

            btn_frame = ctk.CTkFrame(table, fg_color="transparent")
            btn_frame.grid(row=row_idx, column=5, padx=4, sticky="w")

            dl_btn = ctk.CTkButton(
                btn_frame, text="Download", width=80, height=26,
                fg_color="#166534", hover_color="#15803d",
                font=ctk.CTkFont("Segoe UI", 11),
                command=lambda n=name: self._start_download(n)
            )
            dl_btn.pack(side="left", padx=(0, 4))

            copy_btn = ctk.CTkButton(
                btn_frame, text="Copy URL", width=80, height=26,
                fg_color="#1e3a5f", hover_color="#1d4ed8",
                font=ctk.CTkFont("Segoe UI", 11),
                command=lambda u=info["url"]: self._copy_url(u)
            )
            copy_btn.pack(side="left")

            self.rows[name] = {"status": status_lbl, "dl_btn": dl_btn}

        self.progress_bar = ctk.CTkProgressBar(self, width=640, mode="determinate")
        self.progress_bar.pack(pady=(14, 4))
        self.progress_bar.set(0)

        self.dl_status = ctk.CTkLabel(self, text="", font=ctk.CTkFont("Segoe UI", 11), text_color="#94a3b8")
        self.dl_status.pack()

        ctk.CTkButton(self, text="Close", command=self._close,
                      fg_color="#374151", hover_color="#4b5563").pack(pady=12)

    def _refresh_status(self):
        for name, row in self.rows.items():
            if model_is_cached(name):
                row["status"].configure(text="✅ Ready", text_color="#22c55e")
                row["dl_btn"].configure(state="disabled", text="Installed")
            else:
                row["status"].configure(text="⬇ Missing", text_color="#f59e0b")
                row["dl_btn"].configure(state="normal", text="Download")

    def _copy_url(self, url: str):
        self.clipboard_clear()
        self.clipboard_append(url)
        self.dl_status.configure(text="✅ URL copied to clipboard!", text_color="#22c55e")

    def _start_download(self, model_name: str):
        threading.Thread(target=self._download, args=(model_name,), daemon=True).start()

    def _download(self, model_name: str):
        url = WHISPER_MODELS[model_name]["url"]
        os.makedirs(WHISPER_CACHE_DIR, exist_ok=True)
        filename = url.split("/")[-1]
        dest = os.path.join(WHISPER_CACHE_DIR, filename)

        self.dl_status.configure(text=f"Downloading {model_name}...", text_color="#f59e0b")
        self.rows[model_name]["dl_btn"].configure(state="disabled", text="Downloading…")

        try:
            def reporthook(count, block_size, total_size):
                if total_size > 0:
                    fraction = min(count * block_size / total_size, 1.0)
                    self.progress_bar.set(fraction)
                    mb_done = count * block_size / 1_000_000
                    mb_total = total_size / 1_000_000
                    self.dl_status.configure(
                        text=f"Downloading {model_name}: {mb_done:.1f} / {mb_total:.1f} MB"
                    )

            urllib.request.urlretrieve(url, dest, reporthook)
            self.dl_status.configure(text=f"✅ {model_name} downloaded!", text_color="#22c55e")
            self._refresh_status()
            if self.on_change:
                self.after(0, self.on_change)
        except Exception as e:
            self.dl_status.configure(text=f"❌ Error: {e}", text_color="#ef4444")
            self.rows[model_name]["dl_btn"].configure(state="normal", text="Retry")


# ─────────────────────────────────────────────────────────────────────────────
# Settings Panel (right sidebar)
# ─────────────────────────────────────────────────────────────────────────────

class SettingsPanel(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master, fg_color="#0f172a", corner_radius=12, border_width=1, border_color="#1e293b")

        self.model    = ctk.StringVar(value="base")
        self.language = ctk.StringVar(value="Turkish")
        self.seg_time = ctk.StringVar(value="600")
        self.output_format = ctk.StringVar(value="Plain Text (.txt)")

        ctk.CTkLabel(
            self, text="⚙  Settings",
            font=ctk.CTkFont("Segoe UI", 13, "bold"), text_color="#64748b"
        ).pack(anchor="w", padx=16, pady=(14, 8))

        self._section("Whisper Model")
        model_frame = ctk.CTkFrame(self, fg_color="transparent")
        model_frame.pack(fill="x", padx=16, pady=(0, 4))
        self.model_combo = ctk.CTkComboBox(
            model_frame,
            variable=self.model,
            values=list(WHISPER_MODELS.keys()),
            state="readonly",
            width=140,
            command=self._update_model_info
        )
        self.model_combo.pack(side="left")
        self.model_info_lbl = ctk.CTkLabel(
            model_frame, text="", font=ctk.CTkFont("Segoe UI", 10), text_color="#94a3b8"
        )
        self.model_info_lbl.pack(side="left", padx=8)
        self._update_model_info(self.model.get())

        self._section("Language")
        ctk.CTkComboBox(
            self,
            variable=self.language,
            values=list(SUPPORTED_LANGUAGES.keys()),
            state="readonly",
            width=180
        ).pack(anchor="w", padx=16, pady=(0, 8))

        self._section("Segment Length (sec)")
        seg_frame = ctk.CTkFrame(self, fg_color="transparent")
        seg_frame.pack(fill="x", padx=16, pady=(0, 8))
        ctk.CTkEntry(seg_frame, textvariable=self.seg_time, width=80).pack(side="left")
        ctk.CTkLabel(seg_frame, text="= 10 min default", font=ctk.CTkFont("Segoe UI", 10),
                     text_color="#475569").pack(side="left", padx=8)

        self._section("Output Format")
        ctk.CTkComboBox(
            self,
            variable=self.output_format,
            values=["Plain Text (.txt)", "Markdown (.md)", "SRT Subtitles (.srt)"],
            state="readonly",
            width=200
        ).pack(anchor="w", padx=16, pady=(0, 8))

        ctk.CTkFrame(self, height=1, fg_color="#1e293b").pack(fill="x", padx=12, pady=12)

        self.model_status_lbl = ctk.CTkLabel(
            self, text="", font=ctk.CTkFont("Segoe UI", 10), text_color="#94a3b8",
            wraplength=200
        )
        self.model_status_lbl.pack(padx=16, pady=(0, 8))
        self._poll_status()

    def _poll_status(self):
        self._check_model_status()
        self.after(2000, self._poll_status)

    def _section(self, label: str):
        ctk.CTkLabel(
            self, text=label.upper(),
            font=ctk.CTkFont("Segoe UI", 9, "bold"),
            text_color="#475569"
        ).pack(anchor="w", padx=16, pady=(10, 2))

    def _update_model_info(self, value):
        info = WHISPER_MODELS.get(value, {})
        self.model_info_lbl.configure(text=info.get("size", ""))
        self._check_model_status()

    def _check_model_status(self):
        if not hasattr(self, 'model_status_lbl'):
            return
        name = self.model.get()
        if model_is_cached(name):
            self.model_status_lbl.configure(text=f"✅ {name} model is ready", text_color="#22c55e")
        else:
            self.model_status_lbl.configure(
                text=f"⚠  {name} model not found. Use Model Manager to download.",
                text_color="#f59e0b"
            )

    def get_language_code(self):
        return SUPPORTED_LANGUAGES.get(self.language.get(), "tr")


# ─────────────────────────────────────────────────────────────────────────────
# Log Panel
# ─────────────────────────────────────────────────────────────────────────────

class LogPanel(ctk.CTkFrame):
    def __init__(self, master):
        super().__init__(master, fg_color="#020617", corner_radius=10)

        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=10, pady=(8, 0))

        ctk.CTkLabel(
            header, text="◉  CONSOLE OUTPUT",
            font=ctk.CTkFont("Consolas", 11, "bold"),
            text_color="#22c55e"
        ).pack(side="left")

        ctk.CTkButton(
            header, text="Clear", width=60, height=22,
            fg_color="#1e293b", hover_color="#334155",
            font=ctk.CTkFont("Segoe UI", 10),
            command=self.clear
        ).pack(side="right")

        self.textbox = ctk.CTkTextbox(
            self, fg_color="#020617", text_color="#22c55e",
            font=ctk.CTkFont("Consolas", 11),
            wrap="word", state="disabled"
        )
        self.textbox.pack(fill="both", expand=True, padx=8, pady=8)

    def write(self, text: str, color: str = "#22c55e"):
        def _do():
            self.textbox.configure(state="normal")
            self.textbox.insert("end", text + "\n")
            self.textbox.see("end")
            self.textbox.configure(state="disabled")
        self.after(0, _do)

    def clear(self):
        self.textbox.configure(state="normal")
        self.textbox.delete("1.0", "end")
        self.textbox.configure(state="disabled")


# ─────────────────────────────────────────────────────────────────────────────
# File Queue Widget
# ─────────────────────────────────────────────────────────────────────────────

class FileQueueWidget(ctk.CTkScrollableFrame):
    def __init__(self, master):
        super().__init__(master, height=120, fg_color="#0f172a", corner_radius=8,
                         label_text="", scrollbar_button_color="#1e293b")
        self.files: list[str] = []

    def add_file(self, path: str):
        if path not in self.files:
            self.files.append(path)
            self._render()

    def add_folder(self, folder: str):
        added = 0
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(MEDIA_EXTENSIONS):
                full = os.path.join(folder, f)
                if full not in self.files:
                    self.files.append(full)
                    added += 1
        self._render()
        return added

    def clear(self):
        self.files.clear()
        self._render()

    def remove(self, path: str):
        if path in self.files:
            self.files.remove(path)
            self._render()

    def _render(self):
        for w in self.winfo_children():
            w.destroy()

        if not self.files:
            ctk.CTkLabel(
                self, text="No files added yet. Use the buttons below.",
                font=ctk.CTkFont("Segoe UI", 11), text_color="#334155"
            ).pack(pady=16)
            return

        for fpath in self.files:
            row = ctk.CTkFrame(self, fg_color="#1e293b", corner_radius=6)
            row.pack(fill="x", padx=4, pady=2)

            icon = "🎵" if fpath.lower().endswith((".mp3", ".wav", ".m4a", ".flac", ".ogg")) else "🎬"
            name = os.path.basename(fpath)
            name_short = (name[:52] + "…") if len(name) > 55 else name

            ctk.CTkLabel(
                row, text=f"{icon}  {name_short}",
                font=ctk.CTkFont("Segoe UI", 11), anchor="w",
                text_color="#e2e8f0"
            ).pack(side="left", padx=10, pady=4, fill="x", expand=True)

            ctk.CTkButton(
                row, text="✕", width=28, height=22,
                fg_color="transparent", hover_color="#374151",
                text_color="#ef4444", font=ctk.CTkFont("Segoe UI", 10),
                command=lambda p=fpath: self.remove(p)
            ).pack(side="right", padx=4)


# ─────────────────────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────────────────────

class WhisperApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title("Transcription Tool")
        self.geometry("1100x760")
        self.minsize(900, 640)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        try:
            self.iconbitmap(resource_path("icon.ico"))
        except Exception:
            pass

        # State
        self.output_dir  = ctk.StringVar()
        self.output_name = ctk.StringVar(value="output")
        self.status_text = ctk.StringVar(value="Idle")
        self.stop_flag   = False
        self.pool        = None
        self.ffmpeg_proc = None

        self._build_ui()

    # ── UI Construction ──────────────────────────────────────────────────────

    def _build_ui(self):
        # ── Header ──
        header = ctk.CTkFrame(self, fg_color="#020617", corner_radius=0, height=64)
        header.pack(fill="x")
        header.pack_propagate(False)

        try:
            from PIL import Image
            self.logo_img = ctk.CTkImage(
                Image.open(resource_path("icon.png")), size=(38, 38)
            )
            ctk.CTkLabel(header, image=self.logo_img, text="").pack(side="left", padx=(20, 8))
        except Exception:
            self.logo_img = None

        ctk.CTkLabel(
            header,
            text="Transcription Tool",
            font=ctk.CTkFont("Segoe UI", 22, "bold"),
            text_color="#22c55e"
        ).pack(side="left", padx=(0, 4))

        ctk.CTkLabel(
            header,
            text="Whisper-powered batch audio / video transcription",
            font=ctk.CTkFont("Segoe UI", 11),
            text_color="#475569"
        ).pack(side="left", padx=4)

        # Status badge
        self.status_badge = ctk.CTkLabel(
            header, textvariable=self.status_text,
            font=ctk.CTkFont("Segoe UI", 11, "bold"),
            text_color="#f0fdf4", fg_color="#166534",
            corner_radius=8, padx=12, pady=4
        )
        self.status_badge.pack(side="right", padx=20)

        ctk.CTkButton(
            header, text="🔧 Model Manager", width=140, height=32,
            fg_color="#1e3a5f", hover_color="#1d4ed8",
            font=ctk.CTkFont("Segoe UI", 11),
            command=lambda: ModelManagerDialog(self, on_change=self.settings._check_model_status)
        ).pack(side="right", padx=6)

        # ── Body ──
        body = ctk.CTkFrame(self, fg_color="#0d1117", corner_radius=0)
        body.pack(fill="both", expand=True, padx=0, pady=0)

        # Left column: main controls
        left = ctk.CTkFrame(body, fg_color="transparent")
        left.pack(side="left", fill="both", expand=True, padx=16, pady=16)

        # Right column: settings
        self.settings = SettingsPanel(body)
        self.settings.pack(side="right", fill="y", padx=(0, 16), pady=16)

        # ── Input Files ──
        self._card_label(left, "📂  Input Files")
        self.file_queue = FileQueueWidget(left)
        self.file_queue.pack(fill="x", pady=(0, 6))

        btn_row = ctk.CTkFrame(left, fg_color="transparent")
        btn_row.pack(fill="x", pady=(0, 12))

        ctk.CTkButton(
            btn_row, text="+ Add File", width=100, height=32,
            fg_color="#166534", hover_color="#15803d",
            command=self._browse_file
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            btn_row, text="+ Add Folder", width=120, height=32,
            fg_color="#1e3a5f", hover_color="#1d4ed8",
            command=self._browse_folder
        ).pack(side="left", padx=(0, 6))
        ctk.CTkButton(
            btn_row, text="Clear All", width=90, height=32,
            fg_color="#374151", hover_color="#4b5563",
            command=self.file_queue.clear
        ).pack(side="left")

        # ── Output ──
        self._card_label(left, "💾  Output")
        out_frame = ctk.CTkFrame(left, fg_color="transparent")
        out_frame.pack(fill="x", pady=(0, 4))

        ctk.CTkLabel(out_frame, text="Folder:", font=ctk.CTkFont("Segoe UI", 11),
                     text_color="#64748b", width=60).pack(side="left")
        ctk.CTkEntry(out_frame, textvariable=self.output_dir, placeholder_text="Select output folder…").pack(
            side="left", fill="x", expand=True, padx=4
        )
        ctk.CTkButton(out_frame, text="Browse", width=80, height=30,
                      fg_color="#1e3a5f", hover_color="#1d4ed8",
                      command=self._browse_output).pack(side="right")

        name_frame = ctk.CTkFrame(left, fg_color="transparent")
        name_frame.pack(fill="x", pady=(4, 12))
        ctk.CTkLabel(name_frame, text="Prefix:", font=ctk.CTkFont("Segoe UI", 11),
                     text_color="#64748b", width=60).pack(side="left")
        ctk.CTkEntry(name_frame, textvariable=self.output_name, width=200).pack(side="left", padx=4)

        # ── Progress ──
        self.progress_bar = ctk.CTkProgressBar(left, mode="determinate", height=12,
                                                progress_color="#22c55e", fg_color="#1e293b")
        self.progress_bar.set(0)
        self.progress_bar.pack(fill="x", pady=(0, 4))

        prog_info = ctk.CTkFrame(left, fg_color="transparent")
        prog_info.pack(fill="x", pady=(0, 10))
        self.prog_label = ctk.CTkLabel(prog_info, text="0 / 0 parts", font=ctk.CTkFont("Segoe UI", 10),
                                       text_color="#475569")
        self.prog_label.pack(side="left")
        self.eta_label = ctk.CTkLabel(prog_info, text="ETA: --", font=ctk.CTkFont("Segoe UI", 10),
                                      text_color="#475569")
        self.eta_label.pack(side="right")

        # ── Action Buttons ──
        action_row = ctk.CTkFrame(left, fg_color="transparent")
        action_row.pack(fill="x", pady=(0, 10))

        self.start_btn = ctk.CTkButton(
            action_row, text="▶  Start Transcription", width=200, height=40,
            fg_color="#166534", hover_color="#15803d",
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            command=self._start
        )
        self.start_btn.pack(side="left", padx=(0, 10))

        self.stop_btn = ctk.CTkButton(
            action_row, text="⏹  Stop", width=100, height=40,
            fg_color="#7f1d1d", hover_color="#991b1b",
            font=ctk.CTkFont("Segoe UI", 13, "bold"),
            command=self._stop, state="disabled"
        )
        self.stop_btn.pack(side="left")

        # ── Log ──
        self.log = LogPanel(left)
        self.log.pack(fill="both", expand=True)

    def _card_label(self, parent, text: str):
        ctk.CTkLabel(
            parent, text=text,
            font=ctk.CTkFont("Segoe UI", 12, "bold"),
            text_color="#94a3b8"
        ).pack(anchor="w", pady=(0, 4))

    # ── Browse Helpers ────────────────────────────────────────────────────────

    def _browse_file(self):
        path = filedialog.askopenfilename(
            filetypes=[("Media Files", "*.mp4 *.mkv *.avi *.mp3 *.wav *.m4a *.flac *.ogg *.webm")]
        )
        if path:
            self.file_queue.add_file(path)
            self.log.write(f"[File] Added: {os.path.basename(path)}")

    def _browse_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            count = self.file_queue.add_folder(folder)
            self.log.write(f"[Folder] Added {count} media files from: {folder}")

    def _browse_output(self):
        path = filedialog.askdirectory()
        if path:
            self.output_dir.set(path)

    # ── Status Helpers ────────────────────────────────────────────────────────

    def _set_status(self, text: str, color: str = "#166534"):
        self.after(0, lambda: (
            self.status_text.set(text),
            self.status_badge.configure(fg_color=color)
        ))

    def _set_progress(self, value: float):
        self.after(0, lambda: self.progress_bar.set(value / 100))

    def _set_eta(self, text: str):
        self.after(0, lambda: self.eta_label.configure(text=text))

    def _set_prog_label(self, text: str):
        self.after(0, lambda: self.prog_label.configure(text=text))

    # ── Core Run Logic ────────────────────────────────────────────────────────

    def _start(self):
        # Pre-flight checks
        if not self.file_queue.files:
            messagebox.showerror("No Input", "Please add at least one media file.")
            return

        out_dir = self.output_dir.get().strip()
        if not out_dir:
            messagebox.showerror("No Output Folder", "Please select an output folder.")
            return

        model_name = self.settings.model.get()
        if not model_is_cached(model_name):
            answer = messagebox.askyesno(
                "Model Not Found",
                f"The '{model_name}' model is not downloaded yet.\n\n"
                "Would you like to open Model Manager to download it?"
            )
            if answer:
                ModelManagerDialog(self, on_change=self.settings._check_model_status)
            return

        self.stop_flag = False
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._set_status("Running…", "#166534")
        threading.Thread(target=self._run, daemon=True).start()

    def _stop(self):
        self.stop_flag = True
        self._set_status("Stopping…", "#7f1d1d")

        if self.ffmpeg_proc:
            try:
                self.ffmpeg_proc.kill()
            except Exception:
                pass

        if self.pool:
            try:
                self.pool.terminate()
            except Exception:
                pass

        self.pool        = None
        self.ffmpeg_proc = None
        self.after(0, lambda: (
            self.start_btn.configure(state="normal"),
            self.stop_btn.configure(state="disabled"),
        ))
        self._set_status("Stopped", "#7f1d1d")

    def _on_close(self):
        self._stop()
        self.destroy()

    def _run(self):
        out_dir     = self.output_dir.get().strip()
        name_prefix = sanitize_filename(self.output_name.get())
        model_name  = self.settings.model.get()
        lang_code   = self.settings.get_language_code()
        workers     = get_worker_count(model_name)

        try:
            os.makedirs(out_dir, exist_ok=True)

            self.log.write(f"[Config] Model: {model_name}  |  Language: {self.settings.language.get()}")
            self.log.write(f"[Config] Workers: {workers}  |  Output: {out_dir}")

            self._set_progress(0)
            self._set_eta("ETA: --")

            start_time = time.time()
            all_parts  = []

            for inp in self.file_queue.files:
                if self.stop_flag:
                    return

                parts = self._split_media(inp, out_dir)
                all_parts.extend(parts)

            if not all_parts:
                messagebox.showerror("Error", "No split parts were created. Check ffmpeg installation.")
                return

            total     = len(all_parts)
            completed = 0

            self.log.write(f"[Parallel] Transcribing {total} segment(s) with {workers} worker(s)…")
            self._set_status("Transcribing…", "#166534")

            ctx       = mp.get_context("spawn")
            self.pool = ctx.Pool(processes=workers)

            try:
                tasks = [(p, model_name, lang_code) for p in all_parts]

                for file_path, text in self.pool.imap_unordered(transcribe_worker, tasks):
                    if self.stop_flag:
                        self.pool.terminate()
                        return

                    self._save_text(file_path, text, out_dir)
                    completed += 1

                    self._set_progress(completed / total * 100)
                    self._set_prog_label(f"{completed} / {total} parts")

                    elapsed   = time.time() - start_time
                    rate      = completed / elapsed if elapsed > 0 else 0
                    remaining = (total - completed) / rate if rate > 0 else 0
                    self._set_eta(f"ETA: {int(remaining)}s")
                    self.log.write(f"[✓] {completed}/{total} — {os.path.basename(file_path)}")

                self.pool.close()
                self.pool.join()

            except Exception as e:
                if self.pool:
                    self.pool.terminate()
                raise
            finally:
                self.pool = None

            if self.stop_flag:
                return

            self._merge_outputs(out_dir, name_prefix, all_parts)

            self._set_progress(100)
            self._set_eta("ETA: done")
            self._set_prog_label(f"{total} / {total} parts")
            self._set_status("Completed ✓", "#166534")
            self.log.write("=" * 60)
            self.log.write("✅  Batch transcription complete!")
            self.log.write(f"    Final output → {out_dir}/{name_prefix}_final.txt")
            self.log.write("=" * 60)
            messagebox.showinfo("Done!", f"Transcription complete.\n\nSaved to:\n{out_dir}")

        except Exception as e:
            self.log.write(f"[ERROR] {e}")
            messagebox.showerror("Error", str(e))
            self._set_status("Error", "#7f1d1d")

        finally:
            self.after(0, lambda: (
                self.start_btn.configure(state="normal"),
                self.stop_btn.configure(state="disabled"),
            ))
            if not self.stop_flag:
                self._set_status("Idle", "#1e3a5f")

    def _save_text(self, file_path: str, text: str, out_dir: str):
        fmt = self.settings.output_format.get()
        if "Markdown" in fmt:
            ext, content = ".md", f"# {os.path.basename(file_path)}\n\n{text}\n"
        elif "SRT" in fmt:
            ext = ".srt"
            # Simple single-block SRT
            content = f"1\n00:00:00,000 --> 99:59:59,999\n{text}\n"
        else:
            ext, content = ".txt", text

        with open(file_path + ext, "w", encoding="utf-8") as f:
            f.write(content)

    def _split_media(self, input_file: str, out_dir: str) -> list:
        ext  = os.path.splitext(input_file)[1].lower()
        base = sanitize_filename(os.path.splitext(os.path.basename(input_file))[0])

        output_ext = ext if ext in [".mp3", ".wav", ".m4a", ".flac"] else ".mp4"
        pattern    = os.path.join(out_dir, f"{base}_part_%03d{output_ext}")

        seg_time = self.settings.seg_time.get().strip() or "600"

        ffmpeg = get_ffmpeg_path()
        if not ffmpeg:
            raise FileNotFoundError(
                "ffmpeg bulunamadı. ffmpeg.exe'yi uygulama klasörüne koyun "
                "veya sistem PATH'ine ekleyin."
            )

        cmd = [
            ffmpeg, "-y", "-i", input_file,
            "-f", "segment",
            "-segment_time", seg_time,
            "-reset_timestamps", "1",
            "-c", "copy",
            pattern
        ]

        self.log.write(f"[Split] {os.path.basename(input_file)} → segments of {seg_time}s")

        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.ffmpeg_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            creationflags=creationflags
        )

        for line in self.ffmpeg_proc.stdout:
            if self.stop_flag:
                return []
            line = line.strip()
            if line:
                self.log.write(line)

        self.ffmpeg_proc.wait()
        self.ffmpeg_proc = None

        files = sorted([
            f for f in os.listdir(out_dir)
            if f.startswith(base + "_part_") and f.lower().endswith(output_ext)
        ])
        return [os.path.join(out_dir, f) for f in files]

    def _merge_outputs(self, out_dir: str, name_prefix: str, all_parts: list):
        final_path = os.path.join(out_dir, f"{name_prefix}_final.txt")
        fmt = self.settings.output_format.get()
        ext = ".md" if "Markdown" in fmt else ".srt" if "SRT" in fmt else ".txt"
        final_path = os.path.join(out_dir, f"{name_prefix}_final{ext}")

        with open(final_path, "w", encoding="utf-8") as out:
            for part_file in sorted(all_parts):
                txt_file = part_file + ext
                if not os.path.exists(txt_file):
                    # fallback to .txt
                    txt_file = part_file + ".txt"
                if not os.path.exists(txt_file):
                    continue
                out.write(f"\n\n===== {os.path.basename(part_file)} =====\n\n")
                with open(txt_file, encoding="utf-8") as part:
                    out.write(part.read().strip() + "\n")

        self.log.write(f"[Merge] Final output: {final_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    mp.freeze_support()

    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass

    app = WhisperApp()
    app.mainloop()
