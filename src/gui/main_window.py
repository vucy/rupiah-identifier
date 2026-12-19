"""Tkinter desktop interface for the Rupiah identifier with IP Webcam support."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import queue
import threading

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

from config.settings import APP_NAME, APP_VERSION
from src.input.image_loader import ImageLoadError, load_image
from src.input.camera_manager import CameraError, CameraManager
from src.gui.inference_task import execute_inference


class GUIError(ValueError):
    """Raised for invalid GUI image state or presentation input."""


@dataclass(frozen=True, slots=True)
class ImageSession:
    """Validated immutable reference to the currently selected source image."""

    path: Path
    image_bgr: np.ndarray

    @classmethod
    def create(cls, path: str | Path, image_bgr: np.ndarray) -> "ImageSession":
        if not isinstance(path, (str, Path)):
            raise GUIError("Path gambar harus berupa string atau pathlib.Path.")
        try:
            normalized_path = Path(path).expanduser()
        except (TypeError, ValueError, OSError) as exc:
            raise GUIError(f"Path gambar tidak valid: {exc}") from exc
        if not isinstance(image_bgr, np.ndarray):
            raise GUIError("Gambar harus berupa NumPy ndarray.")
        if image_bgr.size == 0 or image_bgr.dtype != np.uint8:
            raise GUIError("Gambar harus berupa citra uint8 yang tidak kosong.")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise GUIError("Gambar harus memiliki tiga kanal BGR.")
        if image_bgr.shape[0] < 32 or image_bgr.shape[1] < 32:
            raise GUIError("Resolusi gambar minimal 32x32 piksel.")
        return cls(normalized_path, np.ascontiguousarray(image_bgr.copy()))


def format_rupiah(value: int) -> str:
    """Format a non-negative integer Rupiah amount."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise GUIError("Nominal harus berupa integer non-negatif.")
    return f"Rp{value:,}".replace(",", ".")


def format_confidence_threshold(value: float) -> str:
    """Format the ResNet18 max-softmax rejection threshold."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise GUIError("Confidence threshold harus berupa angka finite.")
    if not 0.0 <= float(value) <= 1.0:
        raise GUIError("Confidence threshold harus berada pada rentang 0 sampai 1.")
    return f"{float(value):.2f}"


class RupiahIdentifierApp:
    """Tkinter controller; camera capture and inference never block the UI thread."""

    def __init__(
        self,
        root: tk.Tk,
        *,
        image_loader: Callable[[str | Path], np.ndarray] = load_image,
        camera_manager: CameraManager | None = None,
    ) -> None:
        if root is None:
            raise GUIError("Root Tkinter wajib disediakan.")
        if not callable(image_loader):
            raise GUIError("image_loader harus callable.")
        self.root = root
        self.image_loader = image_loader
        self.session: ImageSession | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._result_photos: list[ImageTk.PhotoImage] = []
        self.pipeline = None
        self.last_result = None
        self._inference_queue: queue.Queue[tuple[str, object, object]] = queue.Queue(maxsize=1)
        self._inference_thread: threading.Thread | None = None
        self.camera_manager = camera_manager if camera_manager is not None else CameraManager()
        if not callable(getattr(self.camera_manager, "connect", None)) or not callable(
            getattr(self.camera_manager, "disconnect", None)
        ) or not callable(getattr(self.camera_manager, "get_latest_frame", None)):
            raise GUIError("camera_manager tidak menyediakan interface yang diperlukan.")
        self._camera_connect_thread: threading.Thread | None = None
        self._camera_queue: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)
        self._camera_preview_paused = False
        self._closing = False
        self._build_window()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_window(self) -> None:
        self.root.title(f"{APP_NAME} v{APP_VERSION}")
        self.root.geometry("1180x760")
        self.root.minsize(900, 600)
        style = ttk.Style(self.root)
        try:
            if "clam" in style.theme_names():
                style.theme_use("clam")
        except tk.TclError:
            pass

        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill=tk.BOTH, expand=True)
        header = ttk.Frame(outer)
        header.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(header, text="RUPIAH IDENTIFIER", font=("Segoe UI", 18, "bold")).pack(anchor=tk.W)
        ttk.Label(
            header,
            text="Sistem Identifikasi Jumlah Nominal Uang Kertas Rupiah Berdasarkan Citra",
        ).pack(anchor=tk.W, pady=(3, 0))

        toolbar = ttk.Frame(outer)
        toolbar.pack(fill=tk.X, pady=(0, 6))
        self.open_button = ttk.Button(toolbar, text="Pilih Gambar", command=self.choose_image)
        self.open_button.pack(side=tk.LEFT)
        self.process_button = ttk.Button(
            toolbar, text="Proses Identifikasi", command=self.process_image, state=tk.DISABLED
        )
        self.process_button.pack(side=tk.LEFT, padx=(8, 0))
        self.status_var = tk.StringVar(value="Pilih gambar atau hubungkan IP Webcam untuk memulai.")
        ttk.Label(toolbar, textvariable=self.status_var).pack(side=tk.LEFT, padx=(16, 0))

        camera_bar = ttk.Frame(outer)
        camera_bar.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(camera_bar, text="URL IP Webcam:").pack(side=tk.LEFT, padx=(0, 5))
        self.camera_url_var = tk.StringVar(value="")
        self.camera_url_entry = ttk.Entry(camera_bar, textvariable=self.camera_url_var, width=42)
        self.camera_url_entry.pack(side=tk.LEFT)
        self.camera_connect_button = ttk.Button(
            camera_bar, text="Hubungkan Kamera", command=self.connect_camera
        )
        self.camera_connect_button.pack(side=tk.LEFT, padx=(7, 0))
        self.camera_disconnect_button = ttk.Button(
            camera_bar, text="Putuskan Kamera", command=self.disconnect_camera, state=tk.DISABLED
        )
        self.camera_disconnect_button.pack(side=tk.LEFT, padx=(7, 0))
        self.snapshot_button = ttk.Button(
            camera_bar, text="Ambil Snapshot", command=self.capture_snapshot, state=tk.DISABLED
        )
        self.snapshot_button.pack(side=tk.LEFT, padx=(7, 0))

        content = ttk.Panedwindow(outer, orient=tk.HORIZONTAL)
        content.pack(fill=tk.BOTH, expand=True)
        preview_frame = ttk.LabelFrame(content, text="Pratinjau Citra", padding=8)
        result_frame = ttk.LabelFrame(content, text="Hasil Identifikasi", padding=8)
        content.add(preview_frame, weight=3)
        content.add(result_frame, weight=2)
        self.preview_label = ttk.Label(
            preview_frame, text="Belum ada gambar dipilih", anchor=tk.CENTER, justify=tk.CENTER
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        self.file_var = tk.StringVar(value="File: -")
        ttk.Label(result_frame, textvariable=self.file_var, wraplength=360).pack(
            anchor=tk.W, pady=(0, 12)
        )
        ttk.Label(result_frame, text="RINGKASAN NOMINAL", font=("Segoe UI", 11, "bold")).pack(
            anchor=tk.W, pady=(0, 6)
        )
        self.summary_tree = ttk.Treeview(
            result_frame, columns=("nominal", "count", "subtotal"), show="headings", height=9
        )
        self.summary_tree.heading("nominal", text="Nominal")
        self.summary_tree.heading("count", text="Jumlah")
        self.summary_tree.heading("subtotal", text="Subtotal")
        self.summary_tree.column("nominal", width=105, anchor=tk.W)
        self.summary_tree.column("count", width=65, anchor=tk.CENTER)
        self.summary_tree.column("subtotal", width=125, anchor=tk.E)
        self.summary_tree.pack(fill=tk.X, pady=(0, 10))
        for nominal in (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000):
            self.summary_tree.insert(
                "", tk.END, iid=str(nominal),
                values=(format_rupiah(nominal), "0", "Rp0"),
            )

        metrics = ttk.Frame(result_frame)
        metrics.pack(fill=tk.X, pady=(4, 0))
        self.recognized_var = tk.StringVar(value="Lembar dikenali: -")
        self.unknown_var = tk.StringVar(value="Objek unknown: -")
        self.total_var = tk.StringVar(value="TOTAL: -")
        ttk.Label(metrics, textvariable=self.recognized_var).pack(anchor=tk.W)
        ttk.Label(metrics, textvariable=self.unknown_var).pack(anchor=tk.W, pady=3)
        ttk.Separator(metrics).pack(fill=tk.X, pady=8)
        ttk.Label(metrics, textvariable=self.total_var, font=("Segoe UI", 16, "bold")).pack(anchor=tk.W)
        self.integration_var = tk.StringVar(
            value="Pilih gambar atau hubungkan IP Webcam. ResNet18 akan dimuat saat identifikasi pertama."
        )
        self.output_frame = ttk.Frame(result_frame)
        self.output_frame.pack(fill=tk.BOTH, expand=True, pady=(12, 0))
        ttk.Label(
            result_frame, textvariable=self.integration_var, wraplength=360, foreground="#555555"
        ).pack(anchor=tk.W, pady=(16, 0))
        ttk.Label(
            outer,
            text="Stage 16 • GUI Tkinter • IP Webcam • Pipeline identifikasi terintegrasi",
            anchor=tk.E,
        ).pack(fill=tk.X, pady=(10, 0))

    def choose_image(self) -> None:
        """Load a local image without running inference."""
        selected = filedialog.askopenfilename(
            title="Pilih gambar uang kertas",
            filetypes=(("File gambar", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("Semua file", "*.*")),
        )
        if not selected:
            return
        self._camera_preview_paused = True
        try:
            image = self.image_loader(selected)
            session = ImageSession.create(selected, image)
            self.session = session
            self._show_preview(session.image_bgr)
            self.file_var.set(f"File: {session.path.name}")
            self.status_var.set(f"Gambar dimuat: {image.shape[1]} × {image.shape[0]} piksel")
            self.process_button.configure(state=tk.NORMAL)
            self.integration_var.set("Gambar siap diproses.")
            self._reset_summary()
        except (ImageLoadError, GUIError, OSError, ValueError, TypeError) as exc:
            self.session = None
            self.last_result = None
            self.process_button.configure(state=tk.DISABLED)
            self._preview_photo = None
            self.preview_label.configure(image="", text="Gambar gagal dimuat", compound=tk.NONE)
            self.file_var.set("File: -")
            self.status_var.set("Gagal memuat gambar.")
            self._reset_summary()
            messagebox.showerror("Gagal Memuat Gambar", str(exc), parent=self.root)

    def connect_camera(self) -> None:
        """Connect to IP Webcam in a worker thread."""
        if self._camera_connect_thread is not None and self._camera_connect_thread.is_alive():
            return
        if self.camera_manager.is_connected:
            return
        stream_url = self.camera_url_var.get().strip()
        try:
            CameraManager.validate_url(stream_url)
        except CameraError as exc:
            messagebox.showwarning("URL Kamera Tidak Valid", str(exc), parent=self.root)
            return
        self.camera_connect_button.configure(state=tk.DISABLED)
        self.camera_url_entry.configure(state=tk.DISABLED)
        self.status_var.set("Menghubungkan ke IP Webcam...")
        self._camera_connect_thread = threading.Thread(
            target=self._connect_camera_worker, args=(stream_url,),
            name="ip-webcam-connect-worker", daemon=True,
        )
        try:
            self._camera_connect_thread.start()
        except RuntimeError as exc:
            self._camera_connect_thread = None
            self.camera_connect_button.configure(state=tk.NORMAL)
            self.camera_url_entry.configure(state=tk.NORMAL)
            messagebox.showerror("Koneksi Kamera Gagal", str(exc), parent=self.root)
            return
        self.root.after(100, self._poll_camera_connection)

    def _connect_camera_worker(self, stream_url: str) -> None:
        try:
            self.camera_manager.connect(stream_url)
            payload = ("success", "Kamera IP Webcam terhubung.")
        except Exception as exc:
            payload = ("error", exc)
        if self._closing:
            if payload[0] == "success":
                try:
                    self.camera_manager.disconnect()
                except CameraError:
                    pass
            return
        try:
            self._camera_queue.put_nowait(payload)
        except queue.Full:
            return

    def _poll_camera_connection(self) -> None:
        if self._closing:
            return
        try:
            outcome, payload = self._camera_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_camera_connection)
            return
        self._camera_connect_thread = None
        self.camera_url_entry.configure(state=tk.NORMAL)
        if outcome == "error":
            self.camera_connect_button.configure(state=tk.NORMAL)
            self.status_var.set("Koneksi kamera gagal.")
            messagebox.showerror("Koneksi Kamera Gagal", str(payload), parent=self.root)
            return
        self._camera_preview_paused = False
        self.camera_connect_button.configure(state=tk.DISABLED)
        self.camera_disconnect_button.configure(state=tk.NORMAL)
        self.snapshot_button.configure(state=tk.NORMAL)
        self.status_var.set(str(payload))
        self.root.after(40, self._poll_camera_frame)

    def _poll_camera_frame(self) -> None:
        if self._closing:
            return
        if not self.camera_manager.is_connected:
            error = self.camera_manager.last_error
            if error:
                self.status_var.set(error)
                self.disconnect_camera(show_status=False)
            return
        try:
            frame = self.camera_manager.get_latest_frame()
            if frame is not None and not self._camera_preview_paused:
                self._show_preview(frame)
                self.status_var.set(f"Live IP Webcam: {frame.shape[1]} × {frame.shape[0]} piksel")
        except (CameraError, cv2.error, GUIError) as exc:
            self.status_var.set(f"Preview kamera gagal: {exc}")
            self.disconnect_camera(show_status=False)
            return
        self.root.after(40, self._poll_camera_frame)

    def capture_snapshot(self) -> None:
        """Freeze the newest camera frame as the active inference image."""
        try:
            frame = self.camera_manager.get_latest_frame()
            if frame is None:
                raise CameraError("Belum ada frame kamera yang diterima. Tunggu preview muncul.")
            session = ImageSession.create("IP_Webcam_snapshot.jpg", frame)
            self.session = session
            self._camera_preview_paused = True
            self._show_preview(session.image_bgr)
            self.file_var.set("Sumber: IP Webcam (snapshot)")
            self.status_var.set(f"Snapshot diambil: {frame.shape[1]} × {frame.shape[0]} piksel")
            self.process_button.configure(state=tk.NORMAL)
            self.integration_var.set("Snapshot kamera siap diproses.")
            self._reset_summary()
        except (CameraError, GUIError, cv2.error) as exc:
            messagebox.showerror("Gagal Mengambil Snapshot", str(exc), parent=self.root)

    def disconnect_camera(self, *, show_status: bool = True) -> None:
        """Stop the stream while retaining an already captured snapshot."""
        disconnect_error = None
        try:
            self.camera_manager.disconnect()
        except CameraError as exc:
            disconnect_error = exc
        self.camera_connect_button.configure(state=tk.NORMAL)
        self.camera_url_entry.configure(state=tk.NORMAL)
        self.camera_disconnect_button.configure(state=tk.DISABLED)
        self.snapshot_button.configure(state=tk.DISABLED)
        if disconnect_error is not None:
            if show_status:
                messagebox.showerror("Gagal Memutus Kamera", str(disconnect_error), parent=self.root)
            else:
                self.status_var.set(str(disconnect_error))
        elif show_status:
            self.status_var.set("Kamera terputus.")

    def _show_preview(self, image_bgr: np.ndarray) -> None:
        """Render an aspect-ratio-preserving preview within the available panel."""
        if not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            raise GUIError("Citra pratinjau tidak valid.")
        height, width = image_bgr.shape[:2]
        max_width, max_height = 760, 560
        scale = min(max_width / width, max_height / height, 1.0)
        preview_width = max(1, int(round(width * scale)))
        preview_height = max(1, int(round(height * scale)))
        resized = cv2.resize(
            image_bgr, (preview_width, preview_height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._preview_photo = photo
        self.preview_label.configure(image=photo, text="", compound=tk.CENTER)

    def _reset_summary(self) -> None:
        for nominal in (1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000):
            self.summary_tree.item(str(nominal), values=(format_rupiah(nominal), "0", "Rp0"))
        self.recognized_var.set("Lembar dikenali: -")
        self.unknown_var.set("Objek unknown: -")
        self.total_var.set("TOTAL: -")
        for widget in self.output_frame.winfo_children():
            widget.destroy()
        self._result_photos.clear()

    def process_image(self) -> None:
        """Run inference on a worker thread and update Tk widgets on the UI thread."""
        if self.session is None:
            messagebox.showwarning("Gambar Belum Dipilih", "Pilih gambar atau ambil snapshot kamera terlebih dahulu.", parent=self.root)
            return
        if self._inference_thread is not None and self._inference_thread.is_alive():
            return
        self.process_button.configure(state=tk.DISABLED)
        self.open_button.configure(state=tk.DISABLED)
        self.snapshot_button.configure(state=tk.DISABLED)
        self.status_var.set("Memproses citra...")
        self.integration_var.set("Pipeline sedang berjalan di worker thread.")
        self.last_result = None
        self._reset_summary()
        image_snapshot = self.session.image_bgr.copy()
        pipeline_snapshot = self.pipeline
        self._inference_thread = threading.Thread(
            target=self._run_inference_worker, args=(image_snapshot, pipeline_snapshot),
            name="rupiah-inference-worker", daemon=True,
        )
        try:
            self._inference_thread.start()
        except RuntimeError as exc:
            self._inference_thread = None
            self._restore_controls()
            self.status_var.set("Tidak dapat memulai worker inference.")
            messagebox.showerror("Gagal Memproses Gambar", str(exc), parent=self.root)
            return
        self.root.after(75, self._poll_inference_result)

    def _run_inference_worker(self, image_bgr: np.ndarray, pipeline) -> None:
        """Worker entry point; it must never access Tk widgets."""
        try:
            active_pipeline, result = execute_inference(image_bgr, pipeline)
            payload = ("success", active_pipeline, result)
        except Exception as exc:
            payload = ("error", None, exc)
        try:
            self._inference_queue.put_nowait(payload)
        except queue.Full:
            return

    def _poll_inference_result(self) -> None:
        """Poll worker output from Tk's event loop and render it on the UI thread."""
        if self._closing:
            return
        try:
            outcome, pipeline, payload = self._inference_queue.get_nowait()
        except queue.Empty:
            self.root.after(75, self._poll_inference_result)
            return
        self._inference_thread = None
        if outcome == "error":
            self.last_result = None
            self.status_var.set("Identifikasi gagal.")
            self.integration_var.set("Pipeline gagal dijalankan.")
            self._restore_controls()
            messagebox.showerror("Gagal Memproses Gambar", str(payload), parent=self.root)
            return
        try:
            self.pipeline = pipeline
            result = payload
            self.last_result = result
            self._show_preview(result.visualization.annotated_image_bgr)
            aggregation = result.aggregation
            for item in aggregation.counts:
                self.summary_tree.item(
                    str(item.nominal),
                    values=(format_rupiah(item.nominal), str(item.count), format_rupiah(item.subtotal)),
                )
            self.recognized_var.set(f"Lembar dikenali: {aggregation.total_count}")
            self.unknown_var.set(f"Objek unknown: {aggregation.unknown_count}")
            self.total_var.set(f"TOTAL: {format_rupiah(aggregation.total_nominal)}")
            self.integration_var.set(
                f"Kandidat terdeteksi: {len(result.segmentation.objects)} | "
                f"ROI diproses: {len(result.rois)} | "
                f"Threshold UNKNOWN ResNet18: "
                f"{format_confidence_threshold(self.pipeline.confidence_threshold)}"
            )
            self._show_result_panels(result)
            self.status_var.set("Identifikasi selesai.")
        except Exception as exc:
            self.last_result = None
            self.status_var.set("Gagal menampilkan hasil identifikasi.")
            messagebox.showerror("Gagal Menampilkan Hasil", str(exc), parent=self.root)
        finally:
            self._restore_controls()

    def _restore_controls(self) -> None:
        self.open_button.configure(state=tk.NORMAL)
        self.process_button.configure(state=tk.NORMAL if self.session is not None else tk.DISABLED)
        self.snapshot_button.configure(
            state=tk.NORMAL if self.camera_manager.is_connected else tk.DISABLED
        )

    def close(self) -> None:
        """Release camera resources before destroying the Tk window."""
        self._closing = True
        try:
            self.camera_manager.disconnect()
        except CameraError as exc:
            try:
                self.root.destroy()
            except tk.TclError as destroy_exc:
                raise GUIError(f"Gagal menutup aplikasi setelah error kamera: {exc}; {destroy_exc}") from destroy_exc
            return
        try:
            self.root.destroy()
        except tk.TclError as exc:
            raise GUIError(f"Gagal menutup jendela aplikasi: {exc}") from exc

    def _show_result_panels(self, result) -> None:
        """Display ROI montage and summary panel generated by the inference pipeline."""
        for widget in self.output_frame.winfo_children():
            widget.destroy()
        self._result_photos.clear()
        for title, image_bgr in (
            ("ROI", result.visualization.roi_montage_bgr),
            ("Ringkasan visual", result.visualization.summary_panel_bgr),
        ):
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self._result_photos.append(photo)
            ttk.Label(self.output_frame, text=title).pack(anchor=tk.W)
            ttk.Label(self.output_frame, image=photo).pack(anchor=tk.W, pady=(0, 8))


def create_app(root: tk.Tk | None = None) -> RupiahIdentifierApp:
    """Create the application and return its controller."""
    try:
        window = root if root is not None else tk.Tk()
        return RupiahIdentifierApp(window)
    except (tk.TclError, OSError) as exc:
        raise GUIError(f"Tidak dapat menginisialisasi GUI Tkinter: {exc}") from exc
