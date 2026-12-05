"""Tkinter operator UI: Enrol / Identify tabs, aligned crop preview, live webcam overlay.

Run with: python client_side/ui/desktop.py  (uses the pipeline in-process).
"""
from __future__ import annotations

import hashlib
import queue
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import httpx  # noqa: E402
import numpy as np  # noqa: E402
import tkinter as tk  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402
from tkinter import filedialog, messagebox, ttk  # noqa: E402

from app.cache.embedding_cache import EmbeddingCache  # noqa: E402
from app.client import CentralClient  # noqa: E402
from app.config import ClientSettings, load_client_settings  # noqa: E402
from app.pipeline import InferResult, Pipeline  # noqa: E402
from ui.live_overlay import (  # noqa: E402
    draw_top1_overlay,
    fit_frame_to_box,
    format_overlay_label,
)

IMAGE_TYPES = [("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")]


def decode_image_bytes(raw: bytes) -> np.ndarray:
    import io

    with Image.open(io.BytesIO(raw)) as image:
        image.load()
        rgb = np.asarray(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class FaceRecognitionApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.settings: ClientSettings = load_client_settings()
        self.pipeline = Pipeline(self.settings)
        self.cache = EmbeddingCache(self.settings.cache_db)
        self.central = CentralClient(self.settings)
        self.gallery_version = 0
        self.enrol_path: Path | None = None
        self.identify_path: Path | None = None
        self.webcam_frame: np.ndarray | None = None
        self._crop_photo: ImageTk.PhotoImage | None = None
        self._jobs: queue.Queue = queue.Queue()
        self._busy = False
        self._pipeline_lock = threading.Lock()  # one ONNX pipeline shared by UI + live loop
        self.status = tk.StringVar(value="Ready (in-process inference)")
        self.live_status = tk.StringVar(value="Live: stopped")
        self._live_active = False
        self._live_stop: threading.Event | None = None
        self._live_capture: cv2.VideoCapture | None = None
        self._live_capture_thread: threading.Thread | None = None
        self._live_recognition_thread: threading.Thread | None = None
        self._live_frames: queue.Queue = queue.Queue(maxsize=1)
        self._live_results: queue.Queue = queue.Queue(maxsize=1)
        self._live_display_frame: np.ndarray | None = None
        self._live_display_lock = threading.Lock()
        self._live_overlay: dict = {}
        self._live_last_frame: np.ndarray | None = None
        self._live_photo: ImageTk.PhotoImage | None = None
        self._live_after_id: str | None = None
        self._live_configure_after: str | None = None
        self.live_start_button: ttk.Button | None = None
        self.live_stop_button: ttk.Button | None = None
        self.name_var = tk.StringVar()
        self.student_var = tk.StringVar()
        self.enrol_path_var = tk.StringVar(value="No image selected")
        self.identify_path_var = tk.StringVar(value="No image selected")
        self.result_vars = {
            key: tk.StringVar(value="-")
            for key in ("decision", "name", "similarity", "threshold", "latency", "source")
        }
        self._build()
        self.root.after(100, self._poll)

    # ---------------------------------------------------------------- UI --
    def _build(self) -> None:
        self.root.title("Sutram Face Recognition - local client")
        self.root.geometry("900x720")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        notebook = ttk.Notebook(self.root)
        notebook.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        enrol = ttk.Frame(notebook)
        identify = ttk.Frame(notebook)
        notebook.add(enrol, text="Enrol")
        notebook.add(identify, text="Identify")

        self._build_enrol(enrol)
        self._build_identify(identify)

        footer = ttk.Frame(self.root)
        footer.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))
        ttk.Label(footer, textvariable=self.status, anchor="w").pack(side="left", fill="x", expand=True)
        ttk.Button(footer, text="Check local service", command=self._check_service).pack(side="right")

    def _build_enrol(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(1, weight=1)
        form = ttk.LabelFrame(parent, text="New identity")
        form.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=8)
        ttk.Label(form, text="Name:").grid(row=0, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(form, textvariable=self.name_var, width=36).grid(row=0, column=1, sticky="ew", padx=6, pady=4)
        ttk.Label(form, text="Student ID:").grid(row=1, column=0, sticky="w", padx=6, pady=4)
        ttk.Entry(form, textvariable=self.student_var, width=36).grid(row=1, column=1, sticky="ew", padx=6, pady=4)

        picker = ttk.LabelFrame(parent, text="Frame (never sent to the central server)")
        picker.grid(row=1, column=0, columnspan=2, sticky="ew", padx=8, pady=4)
        ttk.Button(picker, text="Choose image...", command=self._pick_enrol).grid(row=0, column=0, padx=6, pady=6)
        ttk.Label(picker, textvariable=self.enrol_path_var).grid(row=0, column=1, sticky="w")
        ttk.Button(picker, text="Enrol embedding", command=self._enrol).grid(row=1, column=0, columnspan=2, padx=6, pady=(0, 8))

        ttk.Label(
            parent,
            text="The client pipeline detects, aligns and embeds locally; only the "
                 "embedding + hashed metadata reach the central backend.",
            wraplength=680, justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", padx=10, pady=8)

    def _build_identify(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=0)
        parent.rowconfigure(1, weight=1)
        parent.rowconfigure(2, weight=4)  # live video gets most of the vertical space
        parent.rowconfigure(3, weight=0)
        picker = ttk.LabelFrame(parent, text="Probe frame")
        picker.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=8)
        ttk.Button(picker, text="Choose image...", command=self._pick_identify).grid(row=0, column=0, padx=6, pady=6)
        ttk.Button(picker, text="Capture webcam frame", command=self._capture_webcam).grid(row=0, column=1, padx=6, pady=6)
        ttk.Label(picker, textvariable=self.identify_path_var).grid(row=1, column=0, columnspan=2, sticky="w", padx=6)
        ttk.Button(picker, text="Identify", command=self._identify).grid(row=2, column=0, columnspan=2, padx=6, pady=(0, 8))

        results = ttk.LabelFrame(parent, text="Result")
        results.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)
        labels = [
            ("Decision", "decision"), ("Name", "name"), ("Similarity", "similarity"),
            ("Threshold", "threshold"), ("Latency (ms)", "latency"), ("Source", "source"),
        ]
        for row, (title, key) in enumerate(labels):
            ttk.Label(results, text=f"{title}:").grid(row=row, column=0, sticky="w", padx=8, pady=3)
            ttk.Label(results, textvariable=self.result_vars[key]).grid(row=row, column=1, sticky="w", pady=3)

        preview = ttk.LabelFrame(parent, text="Aligned crop (from local pipeline)")
        preview.grid(row=1, column=1, sticky="nsew", padx=8, pady=4)
        self.crop_label = ttk.Label(preview, text="No crop yet")
        self.crop_label.pack(expand=True, fill="both", padx=12, pady=12)

        live_frame = ttk.LabelFrame(parent, text="Live webcam (top-1 face)")
        live_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=8, pady=4)
        controls = ttk.Frame(live_frame)
        controls.pack(fill="x", padx=6, pady=4)
        self.live_start_button = ttk.Button(
            controls, text="Start live recognition", command=self._start_live
        )
        self.live_start_button.pack(side="left", padx=4)
        self.live_stop_button = ttk.Button(
            controls, text="Stop live recognition", command=self._stop_live, state="disabled"
        )
        self.live_stop_button.pack(side="left", padx=4)
        ttk.Label(controls, textvariable=self.live_status, anchor="w").pack(
            side="left", fill="x", expand=True, padx=6
        )
        self.live_label = ttk.Label(live_frame, text="Live feed stopped", anchor="center")
        self.live_label.pack(expand=True, fill="both", padx=12, pady=12)
        self.live_label.bind("<Configure>", self._on_live_configure)

        cache_frame = ttk.Frame(parent)
        cache_frame.grid(row=3, column=0, columnspan=2, sticky="ew", padx=8, pady=8)
        ttk.Button(cache_frame, text="Clear recognition cache", command=self._clear_cache).pack(side="left", padx=6)
        ttk.Label(
            cache_frame,
            text=f"Local cache key: {self.settings.client_tenant_id} / {self.settings.embedder_id}",
        ).pack(side="left", padx=6)

    # ---------------------------------------------------------- threading --
    def _run(self, task, done) -> None:
        if self._busy:
            messagebox.showinfo("Busy", "Another operation is still running.")
            return
        self._busy = True
        self.status.set("Working...")

        def worker() -> None:
            try:
                value = task()
            except Exception as exc:  # surface all failures instead of silently ignoring
                self._jobs.put(("error", done, exc))
            else:
                self._jobs.put(("done", done, value))

        threading.Thread(target=worker, daemon=True).start()

    def _poll(self) -> None:
        try:
            kind, callback, value = self._jobs.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll)
            return
        self._busy = False
        if kind == "error":
            self.status.set("Failed")
            messagebox.showerror("Error", str(value))
        else:
            callback(value)
            self.status.set("Ready (in-process inference)")
        self.root.after(100, self._poll)

    # ------------------------------------------------------------ actions --
    def _pick_enrol(self) -> None:
        path = filedialog.askopenfilename(title="Enrolment frame", filetypes=IMAGE_TYPES)
        if path:
            self.enrol_path = Path(path)
            self.enrol_path_var.set(path)

    def _pick_identify(self) -> None:
        path = filedialog.askopenfilename(title="Probe frame", filetypes=IMAGE_TYPES)
        if path:
            self.identify_path = Path(path)
            self.webcam_frame = None
            self.identify_path_var.set(path)

    def _capture_webcam(self) -> None:
        capture = cv2.VideoCapture(0)
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok or frame is None:
            messagebox.showerror("Webcam", "Could not read a frame from the webcam.")
            return
        self.webcam_frame = frame
        self.identify_path = None
        self.identify_path_var.set(f"Webcam frame {frame.shape[1]}x{frame.shape[0]} (in memory)")

    # ------------------------------------------------- shared identify path --
    def _probe_payload(self, result: InferResult, raw: bytes) -> dict:
        """Embedding-only identify request (no pixels leave this machine)."""
        return {
            "model_id": result.model_id,
            "dim": result.dim,
            "preprocess_signature": result.preprocess_signature,
            "embedding": result.embedding.tolist(),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "detector_id": result.detector_id,
            "camera_id": "kiosk-ui",
            "captured_at": utc_now(),
            "latency_ms": result.latency_ms,
        }

    def _resolve_identity(self, result: InferResult, raw: bytes) -> dict:
        """Cache lookup first; central backend only on miss. Used by both modes."""
        tenant = self.settings.client_tenant_id
        cached = self.cache.lookup(
            result.embedding,
            tenant_id=tenant,
            model_id=result.model_id,
            dim=result.dim,
            threshold=self.settings.cosine_threshold,
            gallery_version=self.gallery_version,
            signature=result.preprocess_signature,
        )
        if cached is not None:
            body = {
                "decision": "known",
                "name": cached.name,
                "student_id": cached.student_id,
                "similarity": cached.similarity,
                "threshold": cached.threshold,
                "gallery_version": cached.gallery_version,
                "source": "local-cache (no central request)",
            }
        else:
            body, header_version = self.central.identify(self._probe_payload(result, raw))
            version = header_version or int(body.get("gallery_version") or self.gallery_version)
            if version > self.gallery_version:
                self.cache.invalidate_older(tenant, result.model_id, version)
                self.gallery_version = version
            if body["decision"] == "known" and body.get("student_id"):
                self.cache.upsert(
                    result.embedding,
                    tenant_id=tenant,
                    model_id=result.model_id,
                    identity_id=body["identity_id"],
                    student_id=body["student_id"],
                    name=body["name"],
                    similarity=body["similarity"] or 0.0,
                    threshold=body["threshold"],
                    gallery_version=version,
                    dim=result.dim,
                    signature=result.preprocess_signature,
                )
            body["source"] = "central backend"
        body["box"] = list(result.detection.box)
        body["latency_ms"] = result.latency_ms
        return body

    def _update_result_labels(self, body: dict) -> None:
        decision = str(body.get("decision", "unknown"))
        self.result_vars["decision"].set(decision.upper())
        self.result_vars["name"].set(
            body.get("name") or ("UNKNOWN" if decision != "known" else "-")
        )
        similarity = body.get("similarity")
        self.result_vars["similarity"].set(
            "-" if similarity is None else f"{similarity:.4f}"
        )
        self.result_vars["threshold"].set(str(body.get("threshold", "-")))
        latency = body.get("latency_ms")
        self.result_vars["latency"].set("-" if latency is None else f"{latency:.1f}")
        self.result_vars["source"].set(str(body.get("source", "central backend")))

    def _enrol(self) -> None:
        name, student_id = self.name_var.get().strip(), self.student_var.get().strip()
        if not self.enrol_path or not name or not student_id:
            messagebox.showwarning("Enrol", "Choose an image and enter both name and student ID.")
            return
        path = self.enrol_path

        def task():
            raw = path.read_bytes()
            result = self.pipeline.infer_frame(decode_image_bytes(raw))
            payload = {
                "name": name,
                "student_id": student_id,
                "model_id": result.model_id,
                "dim": result.dim,
                "preprocess_signature": result.preprocess_signature,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "embedding": result.embedding.tolist(),
            }
            return result, self.central.enroll(payload)

        def done(value):
            result, response = value
            self._show_crop(result.aligned_crop_bgr)
            self.gallery_version = max(self.gallery_version, int(response["gallery_version"]))
            messagebox.showinfo(
                "Enrolled",
                f"{student_id} enrolled as identity {response['identity_id']}\n"
                f"Gallery version: {response['gallery_version']}",
            )

        self._run(task, done)

    def _identify(self) -> None:
        if self.webcam_frame is None and self.identify_path is None:
            messagebox.showwarning("Identify", "Choose an image or capture a webcam frame first.")
            return
        frame = None if self.webcam_frame is None else self.webcam_frame.copy()
        path = self.identify_path

        def task():
            if frame is not None:
                ok, encoded = cv2.imencode(".jpg", frame)
                if not ok:
                    raise RuntimeError("could not encode webcam frame")
                raw = encoded.tobytes()
                bgr = frame
            else:
                raw = path.read_bytes()
                bgr = decode_image_bytes(raw)
            with self._pipeline_lock:
                result = self.pipeline.infer_frame(bgr)
            return result, self._resolve_identity(result, raw)

        def done(value):
            result, body = value
            self._show_crop(result.aligned_crop_bgr)
            self._update_result_labels(body)

        self._run(task, done)

    def _clear_cache(self) -> None:
        removed = self.cache.clear()
        messagebox.showinfo("Cache cleared", f"Deleted {removed} cached embedding(s).")

    def _check_service(self) -> None:
        url = f"http://{self.settings.inference_host}:{self.settings.inference_port}/health"

        def task():
            response = httpx.get(url, timeout=1.5)
            response.raise_for_status()
            return response.json()

        def done(value):
            messagebox.showinfo(
                "Local inference service",
                f"Reachable at {url}\n{value.get('detector')} / {value.get('embedder')}",
            )

        self._run(task, done)

    # ------------------------------------------------------------- live --
    def _start_live(self) -> None:
        if self._live_active:
            return
        if self._busy:
            messagebox.showinfo("Busy", "Wait for the current operation to finish.")
            return
        capture = (
            cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if hasattr(cv2, "CAP_DSHOW")
            else cv2.VideoCapture(0)
        )
        if not capture.isOpened() and hasattr(cv2, "CAP_DSHOW"):
            capture.release()
            capture = cv2.VideoCapture(0)  # fallback for cameras that dislike DirectShow
        if not capture.isOpened():
            capture.release()
            messagebox.showerror("Webcam", "Could not open the webcam for live recognition.")
            return

        self._live_capture = capture
        self._live_active = True
        self._live_stop = threading.Event()
        self._live_frames = queue.Queue(maxsize=1)
        self._live_results = queue.Queue(maxsize=1)
        self._live_overlay = {}
        self._live_last_frame = None
        if self._live_configure_after is not None:
            try:
                self.root.after_cancel(self._live_configure_after)
            except Exception:
                pass
            self._live_configure_after = None
        with self._live_display_lock:
            self._live_display_frame = None
        if self.live_start_button is not None:
            self.live_start_button.config(state="disabled")
        if self.live_stop_button is not None:
            self.live_stop_button.config(state="normal")
        self.live_status.set("Live: starting...")

        self._live_capture_thread = threading.Thread(
            target=self._live_capture_worker, daemon=True
        )
        self._live_recognition_thread = threading.Thread(
            target=self._live_recognition_worker, daemon=True
        )
        self._live_capture_thread.start()
        self._live_recognition_thread.start()
        self._live_tick()

    def _live_capture_worker(self) -> None:
        """Keep only the newest frame: video stays fluid while inference lags."""
        stop, capture = self._live_stop, self._live_capture
        if stop is None or capture is None:
            return
        while not stop.is_set():
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            with self._live_display_lock:
                self._live_display_frame = frame
            while not self._live_frames.empty():
                try:
                    self._live_frames.get_nowait()
                except queue.Empty:
                    break
            try:
                self._live_frames.put_nowait(frame)
            except queue.Full:
                pass

    def _live_recognition_worker(self) -> None:
        """Infer + resolve identity off the Tk thread; never touch widgets here."""
        stop = self._live_stop
        if stop is None:
            return
        while not stop.is_set():
            try:
                frame = self._live_frames.get(timeout=0.25)
            except queue.Empty:
                continue
            try:
                ok, encoded = cv2.imencode(".jpg", frame)
                if not ok:
                    raise RuntimeError("could not encode webcam frame")
                with self._pipeline_lock:
                    result = self.pipeline.infer_frame(frame)
                body = self._resolve_identity(result, encoded.tobytes())
            except Exception as exc:
                body = {
                    "decision": "error", "error": str(exc), "box": None,
                    "latency_ms": 0.0, "source": "error",
                }
            while not self._live_results.empty():
                try:
                    self._live_results.get_nowait()
                except queue.Empty:
                    break
            try:
                self._live_results.put_nowait(body)
            except queue.Full:
                pass

    def _live_tick(self) -> None:
        """Tk-thread renderer: overlay the latest result on the latest camera frame."""
        if not self._live_active:
            return
        while True:
            try:
                body = self._live_results.get_nowait()
            except queue.Empty:
                break
            self._live_overlay = body
            if body.get("decision") == "error":
                self.result_vars["decision"].set("ERROR")
                self.result_vars["name"].set(str(body.get("error", ""))[:100])
                self.result_vars["source"].set("error")
            else:
                self._update_result_labels(body)
            latency = float(body.get("latency_ms") or 0.0)
            self.live_status.set(f"Live: {body.get('source', '?')} | {latency:.0f} ms")

        with self._live_display_lock:
            frame = None if self._live_display_frame is None else self._live_display_frame.copy()
        if frame is not None:
            overlay = self._live_overlay
            if overlay.get("box") is not None:
                label = format_overlay_label(
                    str(overlay.get("decision", "unknown")),
                    name=overlay.get("name"),
                    student_id=overlay.get("student_id"),
                    similarity=overlay.get("similarity"),
                )
                draw_top1_overlay(
                    frame, overlay["box"], label, known=overlay.get("decision") == "known"
                )
            self._show_live_frame(frame)
        self._live_after_id = self.root.after(50, self._live_tick)

    def _on_live_configure(self, event=None) -> None:
        """Re-fit the cached frame when the live panel is resized."""
        if not self._live_active or self._live_last_frame is None:
            return
        if self._live_configure_after is not None:
            try:
                self.root.after_cancel(self._live_configure_after)
            except Exception:
                pass
        self._live_configure_after = self.root.after_idle(self._render_live_frame)

    def _render_live_frame(self) -> None:
        self._live_configure_after = None
        frame = self._live_last_frame
        if frame is None:
            return
        width, height = self.live_label.winfo_width(), self.live_label.winfo_height()
        if width <= 1 or height <= 1:  # widget has not been mapped yet
            width, height = 720, 480
        fitted = fit_frame_to_box(frame, width, height)
        rgb = cv2.cvtColor(fitted, cv2.COLOR_BGR2RGB)
        self._live_photo = ImageTk.PhotoImage(Image.fromarray(rgb))  # keep a reference alive
        self.live_label.configure(image=self._live_photo, text="")

    def _show_live_frame(self, frame: np.ndarray) -> None:
        self._live_last_frame = frame
        self._render_live_frame()

    def _stop_live(self) -> None:
        if not self._live_active:
            return
        self._live_active = False
        if self._live_stop is not None:
            self._live_stop.set()
        if self._live_after_id is not None:
            try:
                self.root.after_cancel(self._live_after_id)
            except Exception:
                pass
            self._live_after_id = None
        if self._live_capture_thread is not None:
            self._live_capture_thread.join(timeout=1.0)
            self._live_capture_thread = None
        if self._live_recognition_thread is not None:
            self._live_recognition_thread.join(timeout=0.5)
            self._live_recognition_thread = None
        if self._live_capture is not None:
            self._live_capture.release()
            self._live_capture = None
        if self.live_start_button is not None:
            self.live_start_button.config(state="normal")
        if self.live_stop_button is not None:
            self.live_stop_button.config(state="disabled")
        if self._live_configure_after is not None:
            try:
                self.root.after_cancel(self._live_configure_after)
            except Exception:
                pass
            self._live_configure_after = None
        self.live_label.configure(image="", text="Live feed stopped")
        self._live_photo = None
        self._live_last_frame = None
        self.live_status.set("Live: stopped")

    def _show_crop(self, crop_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        image.thumbnail((240, 240))
        self._crop_photo = ImageTk.PhotoImage(image)  # keep a reference alive
        self.crop_label.configure(image=self._crop_photo, text="")

    def on_close(self) -> None:
        self._stop_live()
        self.pipeline.close()
        self.cache.close()
        self.central.close()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    app = FaceRecognitionApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
