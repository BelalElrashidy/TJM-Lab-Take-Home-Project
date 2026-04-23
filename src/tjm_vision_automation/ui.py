from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
from PIL import Image

from tjm_vision_automation.config import Settings
from tjm_vision_automation.vision.grounding import DesktopGrounder
from tjm_vision_automation.workflow import run_workflow

ctk.set_appearance_mode("System")
ctk.set_default_color_theme("blue")

class ImagePreviewWindow(ctk.CTkToplevel):
    def __init__(self, parent, image_path: Path):
        super().__init__(parent)
        self.title("Annotated Image Preview")
        self.geometry("960x720")
        
        self.image = Image.open(image_path)
        self.image.thumbnail((1600, 900))
        
        self.ctk_image = ctk.CTkImage(light_image=self.image, dark_image=self.image, size=self.image.size)
        
        # Make the window scrollable if image is large
        self.scroll = ctk.CTkScrollableFrame(self)
        self.scroll.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.label = ctk.CTkLabel(self.scroll, image=self.ctk_image, text="")
        self.label.pack(expand=True)


class App(ctk.CTk):
    def __init__(self, project_root: Path, base_settings: Settings) -> None:
        super().__init__()
        self.title("TJM Vision Automation")
        self.geometry("1024x768")
        self.project_root = project_root
        self.base_settings = base_settings

        self.worker: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.log_queue: queue.Queue[tuple[str, dict[str, object]]] = queue.Queue()
        
        self.last_preview_path: Path | None = None

        self.template_var = ctk.StringVar(value=str(base_settings.template_path(project_root)))
        self.output_var = ctk.StringVar(value=str(base_settings.output_dir()))
        self.retries_var = ctk.StringVar(value=str(base_settings.retries))
        self.retry_delay_var = ctk.StringVar(value=str(base_settings.retry_delay_seconds))
        self.threshold_var = ctk.StringVar(value=str(base_settings.template_threshold))
        self.post_limit_var = ctk.StringVar(value=str(base_settings.post_limit))
        self.status_var = ctk.StringVar(value="Ready")
        self.coords_var = ctk.StringVar(value="Last coordinates: -")

        self._build_layout()
        self._refresh_template_preview()
        self.after(120, self._drain_queue)

    def _build_layout(self) -> None:
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        
        root = ctk.CTkFrame(self)
        root.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)
        root.grid_rowconfigure(3, weight=1)
        root.grid_columnconfigure(0, weight=1)

        # Top Controls
        controls = ctk.CTkFrame(root, fg_color="transparent")
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        self._labeled_path_row(controls, 0, "Template Path:", self.template_var, self._pick_template)
        self._labeled_path_row(controls, 1, "Output Folder:", self.output_var, self._pick_output)

        settings_row = ctk.CTkFrame(controls, fg_color="transparent")
        settings_row.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        
        self._create_setting_input(settings_row, 0, "Retries", self.retries_var)
        self._create_setting_input(settings_row, 1, "Retry Delay (s)", self.retry_delay_var)
        self._create_setting_input(settings_row, 2, "Threshold", self.threshold_var)
        self._create_setting_input(settings_row, 3, "Posts", self.post_limit_var)

        theme_label = ctk.CTkLabel(settings_row, text="Theme:", font=ctk.CTkFont(weight="bold"))
        theme_label.grid(row=0, column=8, padx=(20, 5), sticky="e")
        self.theme_menu = ctk.CTkOptionMenu(
            settings_row, 
            values=["System", "Dark", "Light"],
            command=self._change_theme
        )
        self.theme_menu.grid(row=0, column=9, padx=5, sticky="w")
        self.theme_menu.set("System")

        # Buttons for testing methods
        button_row = ctk.CTkFrame(root, fg_color="transparent")
        button_row.grid(row=1, column=0, sticky="ew", pady=(10, 5))
        
        ctk.CTkButton(button_row, text="Test Basic", command=lambda: self._start_detection_test("grid_template")).pack(side=tk.LEFT, padx=(0, 5))
        ctk.CTkButton(button_row, text="Test Mask", command=lambda: self._start_detection_test("mask")).pack(side=tk.LEFT, padx=5)
        ctk.CTkButton(button_row, text="Test API", command=self._test_api).pack(side=tk.LEFT, padx=5)

        # Main action buttons
        
        
        ctk.CTkButton(button_row, text="Start Full Automation", command=self._start).pack(side=tk.LEFT, padx=(0, 10))
        ctk.CTkButton(button_row, text="Stop", command=self._stop, fg_color="#cc3333", hover_color="#aa2222").pack(side=tk.LEFT, padx=10)
        
        # Set text and border colors to white for the light theme (first element in tuple)
        ctk.CTkButton(
            button_row, 
            text="Open Output Folder", 
            command=self._open_output, 
            fg_color="transparent", 
            border_width=1,
            text_color="black" if ctk.get_appearance_mode() == "Light" else "white",
            border_color="black" if ctk.get_appearance_mode() == "Light" else "white"
        ).pack(side=tk.LEFT, padx=10)

        # Status
        status_row = ctk.CTkFrame(root, fg_color="transparent")
        status_row.grid(row=2, column=0, sticky="ew", pady=(0, 0))
        ctk.CTkLabel(status_row, textvariable=self.status_var, text_color="#aaaaaa").pack(side=tk.LEFT)
        ctk.CTkLabel(status_row, textvariable=self.coords_var, text_color="#aaaaaa").pack(side=tk.RIGHT)

        # Body (Logs and Preview)
        body = ctk.CTkFrame(root, fg_color="transparent")
        body.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=2)

        # Log Section
        log_frame = ctk.CTkFrame(body)
        log_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ctk.CTkLabel(log_frame, text="Run Log", font=ctk.CTkFont(weight="bold")).pack(anchor=tk.W, padx=10, pady=5)
        self.log_text = ctk.CTkTextbox(log_frame, wrap="word")
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # Preview Section
        preview_frame = ctk.CTkFrame(body)
        preview_frame.grid(row=0, column=1, sticky="nsew")
        ctk.CTkLabel(preview_frame, text="Annotated Image Preview", font=ctk.CTkFont(weight="bold")).pack(anchor=tk.W, padx=10, pady=5)
        
        self.preview_label = ctk.CTkLabel(preview_frame, text="No Image Available")
        self.preview_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.view_btn = ctk.CTkButton(preview_frame, text="View Full Image", command=self._view_full_image, state="disabled")
        self.view_btn.pack(pady=(0, 10))

    def _labeled_path_row(self, parent: ctk.CTkFrame, row: int, label: str, variable: ctk.StringVar, browse_cmd) -> None:
        parent.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(parent, text=label, font=ctk.CTkFont(weight="bold")).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=5)
        ctk.CTkEntry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=(0, 10), pady=5)
        ctk.CTkButton(parent, text="Browse...", command=browse_cmd, width=80).grid(row=row, column=2, sticky="e", pady=5)

    def _create_setting_input(self, parent: ctk.CTkFrame, index: int, label: str, variable: ctk.StringVar) -> None:
        col_offset = index * 2
        ctk.CTkLabel(parent, text=label, font=ctk.CTkFont(weight="bold")).grid(row=0, column=col_offset, padx=(0, 5), sticky="e")
        ctk.CTkEntry(parent, textvariable=variable, width=60).grid(row=0, column=col_offset+1, padx=(0, 15), sticky="w")

    def _change_theme(self, new_theme: str) -> None:
        ctk.set_appearance_mode(new_theme)

    def _pick_template(self) -> None:
        selected = filedialog.askopenfilename(
            title="Select Notepad Icon Template",
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")],
        )
        if selected:
            self.template_var.set(selected)

    def _pick_output(self) -> None:
        selected = filedialog.askdirectory(title="Select Output Folder")
        if selected:
            self.output_var.set(selected)

    def _refresh_template_preview(self) -> None:
        # Initial template doesn't have an annotated result yet.
        pass

    def _build_settings(self) -> Settings:
        try:
            retries = max(1, int(self.retries_var.get()))
        except ValueError:
            retries = self.base_settings.retries
            
        try:
            retry_delay = max(0.1, float(self.retry_delay_var.get()))
        except ValueError:
            retry_delay = self.base_settings.retry_delay_seconds
            
        try:
            threshold = max(0.5, min(0.99, float(self.threshold_var.get())))
        except ValueError:
            threshold = self.base_settings.template_threshold
            
        try:
            posts = max(1, int(self.post_limit_var.get()))
        except ValueError:
            posts = self.base_settings.post_limit

        return replace(
            self.base_settings,
            retries=retries,
            retry_delay_seconds=retry_delay,
            template_threshold=threshold,
            post_limit=posts,
            template_path_override=self.template_var.get().strip() or None,
            output_dir_override=self.output_var.get().strip() or None,
        )

    def _start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.status_var.set("Run already in progress")
            return

        approved = messagebox.askyesno(
            title="Start Full Automation",
            message=(
                "This mode will control mouse/keyboard and can affect active windows.\n\n"
                "Use 'Test Detection (Safe)' if you only want screenshot + icon detection.\n\n"
                "Continue with full automation?"
            ),
        )
        if not approved:
            self.status_var.set("Cancelled")
            return

        settings = self._build_settings()
        self.stop_event.clear()
        self.status_var.set("Running full automation")
        self._append_log("Full automation run started")

        self.worker = threading.Thread(target=self._run_worker, args=(settings,), daemon=True)
        self.worker.start()

    def _start_detection_test(self, method: str) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.status_var.set("Run already in progress")
            return

        settings = self._build_settings()
        self.stop_event.clear()
        self.status_var.set(f"Running safe detection test ({method})")
        self._append_log(f"Safe detection test started using method: {method}")

        self.worker = threading.Thread(target=self._run_detection_worker, args=(settings, method), daemon=True)
        self.worker.start()

    def _test_api(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.status_var.set("Run already in progress")
            return

        settings = self._build_settings()
        self.status_var.set("Testing API connection...")
        self._append_log(f"Testing direct connection to {settings.api_url} ...")

        def _worker():
            try:
                from tjm_vision_automation.data.posts_api import fetch_posts
                import urllib3
                urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                
                posts = fetch_posts(
                    api_url=settings.api_url,
                    limit=settings.post_limit,
                    timeout_seconds=settings.api_timeout_seconds,
                    fallback_path=settings.fallback_posts_path(self.project_root)
                )
                count = len(posts)
                if count > 0 and posts[0].title.lower().startswith("offline post"):
                     self.log_queue.put(("info", {"message": f"Network API blocked by firewall. Successfully loaded {count} posts from Offline Fallback Data instead!"}))
                elif count > 0:
                     self.log_queue.put(("info", {"message": f"API Test Success! Retrieved {count} posts. First post: '{posts[0].title}'"}))
                else:
                     self.log_queue.put(("info", {"message": "API Test returned 0 posts."}))
                self.log_queue.put(("api_test_done", {}))
            except Exception as e:
                self.log_queue.put(("error", {"error": f"API Request Failed: {e}"}))
                self.log_queue.put(("api_test_done", {}))

        self.worker = threading.Thread(target=_worker, daemon=True)
        self.worker.start()

    def _stop(self) -> None:
        self.stop_event.set()
        self.status_var.set("Stop requested")
        self._append_log("Stop requested")

    def _open_output(self) -> None:
        output = Path(self.output_var.get().strip() or str(self.base_settings.output_dir()))
        output.mkdir(parents=True, exist_ok=True)
        os.startfile(str(output))

    def _view_full_image(self) -> None:
        if self.last_preview_path and self.last_preview_path.exists():
            ImagePreviewWindow(self, self.last_preview_path)

    def _run_worker(self, settings: Settings) -> None:
        try:
            run_workflow(
                settings=settings,
                project_root=self.project_root,
                progress_callback=lambda event, payload: self.log_queue.put((event, payload)),
                stop_event=self.stop_event,
            )
        except Exception as exc:  # noqa: BLE001
            self.log_queue.put(("error", {"error": str(exc)}))

    def _run_detection_worker(self, settings: Settings, method: str) -> None:
        try:
            grounder = DesktopGrounder(settings=settings, project_root=self.project_root)
            result = grounder.diagnose_icon(settings.target_label, method=method)
            self.log_queue.put(
                (
                    "diagnostic",
                    {
                        "label": result.label,
                        "candidate_count": result.candidate_count,
                        "passed_threshold": result.passed_threshold,
                        "screenshot_path": str(result.screenshot_path),
                        "annotated_path": str(result.annotated_path) if result.annotated_path else "",
                        "debug_map_path": str(result.debug_map_path) if result.debug_map_path else "",
                        "best_source": result.best_candidate.source if result.best_candidate else "",
                        "best_confidence": result.best_candidate.confidence if result.best_candidate else 0.0,
                        "best_point": result.best_candidate.bbox.center if result.best_candidate else ("?", "?"),
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            self.log_queue.put(("error", {"error": str(exc)}))

    def _drain_queue(self) -> None:
        while True:
            try:
                event, payload = self.log_queue.get_nowait()
            except queue.Empty:
                break
            self._handle_event(event, payload)
        self.after(120, self._drain_queue)

    def _handle_event(self, event: str, payload: dict[str, object]) -> None:
        if event == "grounded":
            point = payload.get("point", ("?", "?"))
            self.coords_var.set(f"Last coordinates: {point}")
            self._append_log(
                f"Grounded post {payload.get('post_id')} at {point} via {payload.get('source')} ({payload.get('confidence')})"
            )
            return

        if event == "saved":
            self._append_log(f"Saved post {payload.get('post_id')} -> {payload.get('path')}")
            return

        if event == "post_start":
            self._append_log(f"Processing post {payload.get('post_id')}")
            return

        if event == "summary":
            stopped = payload.get("stopped")
            self.status_var.set("Stopped" if stopped else "Completed")
            self._append_log(
                "Summary: "
                f"processed={payload.get('processed')} "
                f"succeeded={payload.get('succeeded')} "
                f"failed={payload.get('failed')}"
            )
            return

        if event == "diagnostic":
            self.status_var.set("Safe detection complete")
            self.coords_var.set(f"Last coordinates: {payload.get('best_point')}")
            self._append_log(
                "Diagnostic: "
                f"target={payload.get('label')} "
                f"candidates={payload.get('candidate_count')} "
                f"pass={payload.get('passed_threshold')} "
                f"best={payload.get('best_source')}:{payload.get('best_confidence'):.3f}"
            )
            self._append_log(f"Screenshot: {payload.get('screenshot_path')}")
            self._append_log(f"Detected image: {payload.get('annotated_path') or 'not available'}")
            self._append_log(f"Search map: {payload.get('debug_map_path') or 'not available'}")

            image_path = payload.get("debug_map_path") or payload.get("annotated_path")
            if isinstance(image_path, str) and image_path:
                self._show_preview_image(Path(image_path))
            return

        if event == "error":
            self._append_log(f"Error: {payload.get('error')}")
            self.status_var.set("Error")
            return

        if event == "info":
            self._append_log(str(payload.get("message")))
            return

        if event == "api_test_done":
            self.status_var.set("API Test Complete")
            return

    def _append_log(self, message: str) -> None:
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)

    def _show_preview_image(self, path: Path) -> None:
        if not path.exists():
            return
        self.last_preview_path = path
        
        try:
            image = Image.open(path)
            image.thumbnail((400, 400))
            ctk_img = ctk.CTkImage(light_image=image, dark_image=image, size=image.size)
            self.preview_label.configure(image=ctk_img, text="")
            self.preview_label.image = ctk_img # Keep reference
            self.view_btn.configure(state="normal")
        except Exception as exc:
            self._append_log(f"Error loading preview: {exc}")


def run_ui(project_root: Path, base_settings: Settings | None = None) -> int:
    app = App(project_root=project_root, base_settings=base_settings or Settings())
    app.mainloop()
    return 0
