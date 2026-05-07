import argparsep
import queue
import re
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from pathlib import Path

import numpy as np
import sounddevice as sd
import whisper


def record_audio_chunk(seconds: int, sample_rate: int, announce: bool = False) -> np.ndarray:
    if announce:
        print(f"Recording for {seconds}s...")
    audio = sd.rec(
        int(seconds * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()
    return audio.squeeze()


def enhance_audio(audio: np.ndarray) -> np.ndarray:
    """Simple enhancement for noisy mic input."""
    if audio.size == 0:
        return audio

    # Remove DC offset.
    audio = audio - np.mean(audio)

    # Light noise gate using percentile threshold.
    noise_floor = np.percentile(np.abs(audio), 25)
    gate = max(noise_floor * 1.2, 0.005)
    audio = np.where(np.abs(audio) < gate, 0.0, audio)

    # Pre-emphasis improves consonant clarity.
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])

    # Normalize safely.
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    return audio.astype(np.float32)


def transcribe_chunk(
    model,
    audio: np.ndarray,
    sample_rate: int,
    language: str,
    english_only: bool,
    enhance: bool,
) -> str:
    processed_audio = enhance_audio(audio) if enhance else audio

    task = "translate" if english_only else "transcribe"
    lang_value = None if english_only or language == "auto" else language

    result = model.transcribe(
        processed_audio,
        language=lang_value,
        task=task,
        fp16=False,
        temperature=0,
        beam_size=5,
        best_of=5,
        condition_on_previous_text=True,
    )
    return (result.get("text") or "").strip()


def normalize_text(text: str) -> str:
    lowered = text.lower().strip()
    lowered = lowered.replace(".", " ")
    lowered = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def wake_phrase_detected(text: str, wake_phrase: str) -> bool:
    normalized_text = normalize_text(text)
    target = normalize_text(wake_phrase)
    variants = {
        target,
        "text dot ai",
        "text ai",
        "text to ai",
    }
    return any(v and v in normalized_text for v in variants)


def run_cli(args) -> None:
    print("Loading Whisper model. First run may take time...")
    model = whisper.load_model(args.model)
    output_path = Path(args.output)
    output_path.touch(exist_ok=True)

    print("\nVoice-to-text agent is running.")
    print("Press Ctrl+C to stop.\n")

    try:
        while True:
            audio = record_audio_chunk(args.chunk_seconds, args.sample_rate)
            text = transcribe_chunk(
                model,
                audio,
                args.sample_rate,
                args.language,
                args.english_only,
                not args.no_enhance,
            )
            if text:
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                line = f"[{timestamp}] {text}"
                print(line)
                with output_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            else:
                print("[No speech detected]")
    except KeyboardInterrupt:
        print("\nStopped. Transcript saved to:", output_path.resolve())


class VoiceToTextApp:
    def __init__(self, args):
        self.args = args
        self.model = None
        self.model_name = args.model
        self.language = args.language
        self.chunk_seconds = args.chunk_seconds
        self.sample_rate = args.sample_rate
        self.english_only = args.english_only
        self.enhance_audio_enabled = not args.no_enhance
        self.is_running = False
        self.wake_enabled = False
        self.worker = None
        self.wake_worker = None
        self.wake_model = None
        self.message_queue = queue.Queue()
        self.stats_count = 0
        self.output_path = Path(args.output)
        self.output_path.touch(exist_ok=True)

        self.root = tk.Tk()
        self.root.title("Voice To Text - Real App")
        self.root.geometry("900x620")
        self.root.minsize(820, 560)

        self.status_var = tk.StringVar(value="Ready")
        self.model_var = tk.StringVar(value=self.model_name)
        self.language_var = tk.StringVar(value=self.language)
        self.chunk_var = tk.IntVar(value=self.chunk_seconds)
        self.output_var = tk.StringVar(value=str(self.output_path))
        self.sample_rate_var = tk.IntVar(value=self.sample_rate)
        self.english_only_var = tk.BooleanVar(value=self.english_only)
        self.enhance_var = tk.BooleanVar(value=self.enhance_audio_enabled)
        self.wake_phrase_var = tk.StringVar(value=args.wake_word)
        self.wake_status_var = tk.StringVar(value="Wake mode: Off")
        self.count_var = tk.StringVar(value="Lines: 0")

        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(150, self.process_queue)

    def build_ui(self) -> None:
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")

        ttk.Label(top, text="Model").grid(row=0, column=0, sticky="w")
        self.model_combo = ttk.Combobox(
            top, textvariable=self.model_var, values=["tiny", "base", "small", "medium", "large"], width=10
        )
        self.model_combo.grid(row=1, column=0, padx=(0, 10), sticky="w")
        self.model_combo.state(["readonly"])

        ttk.Label(top, text="Language").grid(row=0, column=1, sticky="w")
        self.language_combo = ttk.Combobox(
            top,
            textvariable=self.language_var,
            values=["auto", "en", "hi", "ta", "te", "kn", "ml"],
            width=10,
        )
        self.language_combo.grid(row=1, column=1, padx=(0, 10), sticky="w")
        self.language_combo.state(["readonly"])

        ttk.Label(top, text="Chunk (sec)").grid(row=0, column=2, sticky="w")
        self.chunk_spin = ttk.Spinbox(top, from_=2, to=20, textvariable=self.chunk_var, width=8)
        self.chunk_spin.grid(row=1, column=2, padx=(0, 10), sticky="w")

        ttk.Label(top, text="Sample Rate").grid(row=0, column=3, sticky="w")
        self.sample_spin = ttk.Spinbox(top, from_=8000, to=48000, increment=1000, textvariable=self.sample_rate_var, width=10)
        self.sample_spin.grid(row=1, column=3, padx=(0, 10), sticky="w")

        flags = ttk.Frame(top)
        flags.grid(row=0, column=4, rowspan=2, padx=(0, 12), sticky="w")
        ttk.Checkbutton(
            flags,
            text="Output only English",
            variable=self.english_only_var,
        ).pack(anchor="w")
        ttk.Checkbutton(
            flags,
            text="Enhance microphone audio",
            variable=self.enhance_var,
        ).pack(anchor="w")

        ttk.Label(top, text="Output File").grid(row=0, column=5, sticky="w")
        out_frame = ttk.Frame(top)
        out_frame.grid(row=1, column=5, sticky="ew")
        top.columnconfigure(5, weight=1)
        self.output_entry = ttk.Entry(out_frame, textvariable=self.output_var)
        self.output_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(out_frame, text="Browse", command=self.browse_output).pack(side="left", padx=(6, 0))

        controls = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        controls.pack(fill="x")
        self.start_btn = ttk.Button(controls, text="Start", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(controls, text="Stop", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        ttk.Button(controls, text="Clear", command=self.clear_text).pack(side="left")
        ttk.Button(controls, text="Copy All", command=self.copy_all).pack(side="left", padx=8)
        ttk.Button(controls, text="Save Now", command=self.save_snapshot).pack(side="left")
        self.wake_btn = ttk.Button(controls, text="Wake Mode: ON", command=self.toggle_wake_mode)
        self.wake_btn.pack(side="left", padx=8)
        ttk.Label(controls, textvariable=self.count_var).pack(side="right")

        wake_frame = ttk.Frame(self.root, padding=(10, 0, 10, 4))
        wake_frame.pack(fill="x")
        ttk.Label(wake_frame, text="Wake phrase").pack(side="left")
        ttk.Entry(wake_frame, textvariable=self.wake_phrase_var, width=20).pack(side="left", padx=8)
        ttk.Label(wake_frame, textvariable=self.wake_status_var).pack(side="left", padx=8)

        self.text_box = ScrolledText(self.root, wrap="word", font=("Consolas", 11), padx=8, pady=8)
        self.text_box.pack(padx=10, pady=4, fill="both", expand=True)
        self.text_box.insert("end", "Ready. Select options and click Start.\n")

        status = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        status.pack(fill="x")
        ttk.Label(status, textvariable=self.status_var).pack(anchor="w")

    def append_line(self, text: str) -> None:
        self.text_box.insert("end", text + "\n")
        self.text_box.see("end")
        self.stats_count += 1
        self.count_var.set(f"Lines: {self.stats_count}")

    def clear_text(self) -> None:
        self.text_box.delete("1.0", "end")
        self.stats_count = 0
        self.count_var.set("Lines: 0")

    def browse_output(self) -> None:
        chosen = filedialog.asksaveasfilename(
            title="Choose transcript file",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if chosen:
            self.output_var.set(chosen)

    def copy_all(self) -> None:
        content = self.text_box.get("1.0", "end").strip()
        if not content:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self.status_var.set("Copied transcript to clipboard.")

    def save_snapshot(self) -> None:
        path = Path(self.output_var.get().strip() or "transcript.txt")
        content = self.text_box.get("1.0", "end").strip()
        with path.open("w", encoding="utf-8") as f:
            f.write(content + ("\n" if content else ""))
        self.status_var.set(f"Saved transcript to {path.resolve()}")

    def toggle_wake_mode(self) -> None:
        self.wake_enabled = not self.wake_enabled
        if self.wake_enabled:
            self.wake_status_var.set("Wake mode: Listening for phrase...")
            self.wake_btn.config(text="Wake Mode: OFF")
            self.append_line(f"Wake mode enabled. Say '{self.wake_phrase_var.get()}' to start.")
            if self.wake_worker is None or not self.wake_worker.is_alive():
                self.wake_worker = threading.Thread(target=self.wake_loop, daemon=True)
                self.wake_worker.start()
        else:
            self.wake_status_var.set("Wake mode: Off")
            self.wake_btn.config(text="Wake Mode: ON")
            self.append_line("Wake mode disabled.")

    def wake_loop(self) -> None:
        if self.wake_model is None:
            # Tiny model is enough for trigger phrase detection.
            self.wake_model = whisper.load_model("tiny")
        while self.wake_enabled:
            if self.is_running:
                time.sleep(0.2)
                continue
            audio = record_audio_chunk(2, self.sample_rate)
            text = transcribe_chunk(
                self.wake_model,
                audio,
                self.sample_rate,
                "en",
                False,
                self.enhance_audio_enabled,
            )
            if wake_phrase_detected(text, self.wake_phrase_var.get()):
                self.message_queue.put("__WAKE__")
                time.sleep(1.0)

    def bring_window_front(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def load_model(self, selected_model: str) -> None:
        if self.model is None or self.model_name != selected_model:
            self.status_var.set("Loading model...")
            self.append_line("Loading Whisper model. First run may take time...")
            self.model = whisper.load_model(selected_model)
            self.model_name = selected_model
            self.append_line("Model loaded.")

    def start(self) -> None:
        if self.is_running:
            return
        try:
            self.chunk_seconds = int(self.chunk_var.get())
            self.sample_rate = int(self.sample_rate_var.get())
        except ValueError:
            messagebox.showerror("Invalid input", "Chunk seconds and sample rate must be numbers.")
            return

        self.language = self.language_var.get().strip() or "auto"
        selected_model = self.model_var.get().strip() or "base"
        self.english_only = bool(self.english_only_var.get())
        self.enhance_audio_enabled = bool(self.enhance_var.get())
        self.output_path = Path(self.output_var.get().strip() or "transcript.txt")
        self.output_path.touch(exist_ok=True)

        self.load_model(selected_model)
        self.is_running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status_var.set("Recording...")
        self.append_line(
            f"Started | model={self.model_name} english_only={self.english_only} "
            f"enhance={self.enhance_audio_enabled} chunk={self.chunk_seconds}s"
        )

        self.worker = threading.Thread(target=self.worker_loop, daemon=True)
        self.worker.start()

    def stop(self) -> None:
        self.is_running = False
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status_var.set("Stopped")
        self.append_line(f"Stopped. Transcript saved to: {self.output_path.resolve()}")

    def worker_loop(self) -> None:
        while self.is_running:
            audio = record_audio_chunk(self.chunk_seconds, self.sample_rate, announce=True)
            if not self.is_running:
                break
            text = transcribe_chunk(
                self.model,
                audio,
                self.sample_rate,
                self.language,
                self.english_only,
                self.enhance_audio_enabled,
            )
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            if text:
                line = f"[{timestamp}] {text}"
                with self.output_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
                self.message_queue.put(line)
            else:
                self.message_queue.put("[No speech detected]")

    def process_queue(self) -> None:
        while not self.message_queue.empty():
            item = self.message_queue.get()
            if item == "__WAKE__":
                self.bring_window_front()
                if not self.is_running:
                    self.append_line("Wake phrase detected. Auto-starting transcription.")
                    self.start()
                continue
            self.append_line(item)
        self.root.after(200, self.process_queue)

    def on_close(self) -> None:
        self.is_running = False
        self.wake_enabled = False
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Voice to Text Agent using Whisper")
    parser.add_argument("--model", default="small", help="Whisper model: tiny/base/small/medium/large")
    parser.add_argument("--chunk-seconds", type=int, default=5, help="Recording length per chunk")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Microphone sample rate")
    parser.add_argument("--language", default="auto", help="Language code, e.g. en, hi, ta, te, kn or auto")
    parser.add_argument("--output", default="transcript.txt", help="Output text file")
    parser.add_argument(
        "--english-only",
        action="store_true",
        default=True,
        help="Force output text in English (translates non-English speech)",
    )
    parser.add_argument(
        "--no-enhance",
        action="store_true",
        help="Disable microphone audio enhancement before transcription",
    )
    parser.add_argument("--cli", action="store_true", help="Run terminal mode instead of GUI app")
    parser.add_argument("--wake-word", default="text dot ai", help="Wake phrase to auto-open and start")
    args = parser.parse_args()
    if args.cli:
        run_cli(args)
    else:
        VoiceToTextApp(args).run()


if __name__ == "__main__":
    main()
