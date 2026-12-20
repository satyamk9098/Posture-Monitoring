
import math
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import mediapipe as mp
import numpy as np

try:
    import winsound
except ImportError:
    winsound = None

APP_TITLE = "PostureGuard AI • Studio Prototype 1.2"
VISIBILITY_MIN = 0.55
CALIBRATION_SECONDS = 4.0
ALERT_AFTER_SECONDS = 2.0
RESET_AFTER_SECONDS = 4.0
ALERT_COOLDOWN_SECONDS = 12.0
SOUND_FILE = Path(__file__).resolve().with_name("vandal.wav")
FEATURE_SMOOTHING = 0.28

# Initial thresholds; tune with real users and camera placements.
SIDE_HEAD_SHIFT_THRESHOLD = 0.16       # normalized by shoulder-hip length
SIDE_TORSO_ANGLE_THRESHOLD_DEG = 12.0
FRONT_HEAD_TILT_THRESHOLD_DEG = 15.0
FRONT_SHOULDER_TILT_THRESHOLD_DEG = 15.0
FRONT_HEAD_OFFSET_THRESHOLD = 0.20   # normalized by shoulder width


def angle_from_vertical(dx, dy):
    
    return math.degrees(math.atan2(abs(dx), max(abs(dy), 1e-6)))


def signed_line_angle_deg(p1, p2):
    
    return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))


def median_dict(samples):
    return {key: float(np.median([s[key] for s in samples])) for key in samples[0]}


class PostureAnalyzer:

    def __init__(self, view_name):
        self.view_name = view_name
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self.baseline = None
        self.calibration_samples = []
        self.calibration_started = None
        self.calibrating = False
        self.last_features = None
        self.last_reason = "Waiting for a clear view"
        self.last_good_landmarks = False
        self.smoothed_features = None

    def close(self):
        self.pose.close()

    def start_calibration(self):
        self.calibration_samples = []
        self.smoothed_features = None
        self.calibration_started = time.monotonic()
        self.calibrating = True

    def _get_xy(self, landmarks, idx):
        lm = landmarks[idx]
        return (float(lm.x), float(lm.y)), float(getattr(lm, "visibility", 1.0))

    def analyze(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        if not result.pose_landmarks:
            self.last_good_landmarks = False
            self.last_reason = "No body detected"
            self.last_features = None
            return frame, None, False, self.last_reason

        lms = result.pose_landmarks.landmark
        P = mp.solutions.pose.PoseLandmark

        if self.view_name == "FRONT":
            required = {
                "shoulder_l": P.LEFT_SHOULDER.value, "shoulder_r": P.RIGHT_SHOULDER.value,
                "ear_l": P.LEFT_EAR.value, "ear_r": P.RIGHT_EAR.value,
            }
        else:
        
            required = {
                "shoulder_l": P.LEFT_SHOULDER.value, "shoulder_r": P.RIGHT_SHOULDER.value,
                "hip_l": P.LEFT_HIP.value, "hip_r": P.RIGHT_HIP.value,
                "ear_l": P.LEFT_EAR.value, "ear_r": P.RIGHT_EAR.value,
            }

        points = {}
        visibility = {}
        for name, idx in required.items():
            points[name], visibility[name] = self._get_xy(lms, idx)

        for name, vis in visibility.items():
            if vis < VISIBILITY_MIN:
                self.last_good_landmarks = False
                self.last_reason = f"Landmark unclear: {name.replace('_', ' ')}"
                self.last_features = None
                return frame, result.pose_landmarks, False, self.last_reason

        ear_mid = ((points["ear_l"][0] + points["ear_r"][0]) / 2.0,
                   (points["ear_l"][1] + points["ear_r"][1]) / 2.0)
        
        mid = lambda a, b: ((points[a][0] + points[b][0]) / 2.0,
                            (points[a][1] + points[b][1]) / 2.0)
        shoulder_mid = mid("shoulder_l", "shoulder_r")
        shoulder_width = math.dist(points["shoulder_l"], points["shoulder_r"])

        if self.view_name == "SIDE":
            hip_mid = mid("hip_l", "hip_r")
            shoulder_hip_len = math.dist(shoulder_mid, hip_mid)
            if shoulder_hip_len < 0.035 or shoulder_width < 0.015:
                self.last_good_landmarks = False
                self.last_reason = "Move back so shoulders and hips are visible"
                self.last_features = None
                return frame, result.pose_landmarks, False, self.last_reason

            head_shift = (ear_mid[0] - shoulder_mid[0]) / shoulder_hip_len
            torso_angle = angle_from_vertical(
                shoulder_mid[0] - hip_mid[0],
                shoulder_mid[1] - hip_mid[1]
            )
            features = {
                "head_shift": head_shift,
                "torso_angle": torso_angle,
            }
        else:
            if shoulder_width < 0.02:
                self.last_good_landmarks = False
                self.last_reason = "Move back so shoulders and face are visible"
                self.last_features = None
                return frame, result.pose_landmarks, False, self.last_reason

            ear_line = signed_line_angle_deg(points["ear_l"], points["ear_r"])
            shoulder_line = signed_line_angle_deg(points["shoulder_l"], points["shoulder_r"])
            features = {
                "head_tilt": ear_line,
                "shoulder_tilt": shoulder_line,
                "head_offset": (ear_mid[0] - shoulder_mid[0]) / shoulder_width,
            }

        
        if self.smoothed_features is None or self.smoothed_features.keys() != features.keys():
            self.smoothed_features = features.copy()
        else:
            a = FEATURE_SMOOTHING
            self.smoothed_features = {
                key: (a * features[key] + (1.0 - a) * self.smoothed_features[key])
                for key in features
            }
        self.last_good_landmarks = True
        self.last_features = self.smoothed_features.copy()
        self.last_reason = "Tracking"
        if self.calibrating:
            self.calibration_samples.append(features.copy())
            if time.monotonic() - self.calibration_started >= CALIBRATION_SECONDS:
                if len(self.calibration_samples) >= 12:
                    self.baseline = median_dict(self.calibration_samples)
                    self.calibrating = False
                    self.last_reason = "Calibrated"
                else:
                    self.calibration_samples = []
                    self.calibration_started = time.monotonic()
                    self.last_reason = "Hold still; collecting more samples"

        if result.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                frame, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
            )
        return frame, result.pose_landmarks, True, self.last_reason

    def evaluate(self):
        if not self.last_good_landmarks or self.last_features is None:
            return False, "Landmarks not reliable"
        if self.baseline is None:
            return False, "Press Calibrate"
        f, b = self.last_features, self.baseline
        reasons = []
        if self.view_name == "SIDE":
            head_delta = abs(f["head_shift"] - b["head_shift"])
            torso_delta = abs(f["torso_angle"] - b["torso_angle"])
            if head_delta > SIDE_HEAD_SHIFT_THRESHOLD:
                reasons.append("Head position changed")
            if torso_delta > SIDE_TORSO_ANGLE_THRESHOLD_DEG:
                reasons.append("Torso leaning changed")
        else:
            head_tilt_delta = abs(f["head_tilt"] - b["head_tilt"])
            shoulder_tilt_delta = abs(f["shoulder_tilt"] - b["shoulder_tilt"])
            head_offset_delta = abs(f["head_offset"] - b["head_offset"])
            if head_tilt_delta > FRONT_HEAD_TILT_THRESHOLD_DEG:
                reasons.append("Head tilt")
            if shoulder_tilt_delta > FRONT_SHOULDER_TILT_THRESHOLD_DEG:
                reasons.append("Shoulder tilt")
            if head_offset_delta > FRONT_HEAD_OFFSET_THRESHOLD:
                reasons.append("Head shifted sideways")
        return bool(reasons), ", ".join(reasons)


class CameraWorker(threading.Thread):
    def __init__(self, view_name, camera_index, output_queue, stop_event):
        super().__init__(daemon=True)
        self.view_name = view_name
        self.camera_index = camera_index
        self.output_queue = output_queue
        self.stop_event = stop_event
        self.analyzer = None
        self.error = None
        self.request_calibration = threading.Event()

    def run(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            self.error = f"Could not open camera index {self.camera_index}"
            self._put({"view": self.view_name, "error": self.error})
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.analyzer = PostureAnalyzer(self.view_name)
        try:
            while not self.stop_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    self._put({"view": self.view_name, "error": "Camera frame unavailable"})
                    time.sleep(0.1)
                    continue

                if self.request_calibration.is_set() and self.analyzer:
                    self.analyzer.start_calibration()
                    self.request_calibration.clear()
                display_frame, _, good, status = self.analyzer.analyze(frame)
                bad, reason = self.analyzer.evaluate()
                payload = {
                    "view": self.view_name,
                    "frame": display_frame,
                    "features": self.analyzer.last_features,
                    "baseline": self.analyzer.baseline,
                    "good": good,
                    "status": status,
                    "bad": bad,
                    "reason": reason,
                    "calibrating": self.analyzer.calibrating,
                    "calibration_count": len(self.analyzer.calibration_samples),
                }
                self._put(payload)
        finally:
            if self.analyzer:
                self.analyzer.close()
            cap.release()

    def _put(self, item):
        try:
            self.output_queue.put_nowait(item)
        except queue.Full:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.output_queue.put_nowait(item)
            except queue.Full:
                pass


class PostureGuardApp:
    def __init__(self, root):
        self.root = root
        self.root.title(APP_TITLE)
        self.root.geometry("1240x850")
        self.root.minsize(980, 700)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.output_queue = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.workers = {}
        self.latest = {"SIDE": None, "FRONT": None}
        
        self.mode_var = tk.StringVar(value="Single")
        self.single_view_var = tk.StringVar(value="FRONT")
        self.single_camera_idx = tk.StringVar(value="1")
        
        self.camera_indices = {"SIDE": tk.StringVar(value="0"), "FRONT": tk.StringVar(value="1")}
        self.sound_enabled = tk.BooleanVar(value=True)
        self.sound_status_var = tk.StringVar(value="Sound ready" if SOUND_FILE.is_file() else "Alert WAV missing")
        self.status_var = tk.StringVar(value="Ready. Front view is now optimized for upper body / face tracking.")
        self.alert_state_started = None
        self.good_state_started = None
        self.last_alert_time = 0.0
        self.alert_active = False
        self.closed = False

        self._build_ui()
        self._toggle_mode()
        self.root.after(50, self._poll)

    def _build_ui(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x")
        ttk.Label(header, text="PostureGuard AI", font=("Segoe UI", 20, "bold")).pack(side="left")
        ttk.Label(header, text="v1.2 • Local processing • Prototype", font=("Segoe UI", 10)).pack(side="right")

        controls = ttk.LabelFrame(outer, text="Camera setup", padding=10)
        controls.pack(fill="x", pady=(12, 8))

        ttk.Label(controls, text="Mode:").grid(row=0, column=0, sticky="w", padx=(0, 4))
        mode_cb = ttk.Combobox(controls, textvariable=self.mode_var, values=["Dual", "Single"], width=8, state="readonly")
        mode_cb.grid(row=0, column=1, sticky="w", padx=(0, 14))
        mode_cb.bind("<<ComboboxSelected>>", lambda e: self._toggle_mode())

        self.dynamic_frame = ttk.Frame(controls)
        self.dynamic_frame.grid(row=0, column=2, columnspan=4, sticky="w")

        btn_frame = ttk.Frame(controls)
        btn_frame.grid(row=0, column=6, sticky="e", padx=(10, 0))
        ttk.Button(btn_frame, text="Start", command=self.start_monitoring).pack(side="left", padx=2)
        ttk.Button(btn_frame, text="Stop", command=self.stop_monitoring).pack(side="left", padx=2)
        ttk.Button(btn_frame, text="Calibrate", command=self.calibrate).pack(side="left", padx=3)
        ttk.Checkbutton(btn_frame, text="Sound alerts", variable=self.sound_enabled).pack(side="left", padx=(8, 3))
        ttk.Button(btn_frame, text="Test sound", command=self.test_sound).pack(side="left", padx=3)

        views = ttk.Frame(outer)
        views.pack(fill="both", expand=True, pady=(6, 0))
        self.panel_frames = {}
        self.preview_labels = {}
        self.detail_labels = {}
        for col, view in enumerate(("SIDE", "FRONT")):
            panel = ttk.LabelFrame(views, text=f"{view.title()} view", padding=8)
            panel.grid(row=0, column=col, sticky="nsew", padx=(0, 6) if col == 0 else (6, 0))
            views.columnconfigure(col, weight=1)
            views.rowconfigure(0, weight=1)
            preview = ttk.Label(panel, text="Camera stopped", anchor="center")
            preview.pack(fill="both", expand=True)
            detail = ttk.Label(panel, text="Waiting for camera", justify="left")
            detail.pack(fill="x", pady=(8, 0))
            self.panel_frames[view] = panel
            self.preview_labels[view] = preview
            self.detail_labels[view] = detail

        bottom = ttk.LabelFrame(outer, text="Status", padding=10)
        bottom.pack(fill="x", pady=(10, 0))
        self.status_label = ttk.Label(bottom, textvariable=self.status_var, wraplength=1000)
        self.status_label.pack(anchor="w")
        ttk.Label(bottom, textvariable=self.sound_status_var).pack(anchor="e", pady=(4, 0))

    def _toggle_mode(self):
        for widget in self.dynamic_frame.winfo_children():
            widget.destroy()

        mode = self.mode_var.get()
        if mode == "Dual":
            ttk.Label(self.dynamic_frame, text="Side cam idx:").grid(row=0, column=0, sticky="w")
            ttk.Entry(self.dynamic_frame, textvariable=self.camera_indices["SIDE"], width=5).grid(row=0, column=1, padx=(3, 10))
            ttk.Label(self.dynamic_frame, text="Front cam idx:").grid(row=0, column=2, sticky="w")
            ttk.Entry(self.dynamic_frame, textvariable=self.camera_indices["FRONT"], width=5).grid(row=0, column=3, padx=(3, 0))
            
            self.panel_frames["SIDE"].grid()
            self.panel_frames["FRONT"].grid()
        else:
            ttk.Label(self.dynamic_frame, text="Active View:").grid(row=0, column=0, sticky="w")
            view_cb = ttk.Combobox(self.dynamic_frame, textvariable=self.single_view_var, values=["SIDE", "FRONT"], width=8, state="readonly")
            view_cb.grid(row=0, column=1, sticky="w", padx=(3, 10))
            view_cb.bind("<<ComboboxSelected>>", lambda e: self._update_single_view_visibility())

            ttk.Label(self.dynamic_frame, text="Camera index:").grid(row=0, column=2, sticky="w")
            ttk.Entry(self.dynamic_frame, textvariable=self.single_camera_idx, width=5).grid(row=0, column=3, padx=(3, 0))
            
            self._update_single_view_visibility()

    def _update_single_view_visibility(self):
        active = self.single_view_var.get()
        if active == "SIDE":
            self.panel_frames["SIDE"].grid()
            self.panel_frames["FRONT"].grid_remove()
        else:
            self.panel_frames["FRONT"].grid()
            self.panel_frames["SIDE"].grid_remove()

    def start_monitoring(self):
        if self.workers:
            self.status_var.set("Monitoring is already running.")
            return

        mode = self.mode_var.get()
        try:
            if mode == "Dual":
                side_idx = int(self.camera_indices["SIDE"].get())
                front_idx = int(self.camera_indices["FRONT"].get())
                if side_idx < 0 or front_idx < 0:
                    raise ValueError
                if side_idx == front_idx:
                    messagebox.showwarning("Two views need two cameras", "Side and front views need separate camera devices.")
                    return
                targets = [("SIDE", side_idx), ("FRONT", front_idx)]
            else:
                cam_idx = int(self.single_camera_idx.get())
                if cam_idx < 0:
                    raise ValueError
                active_view = self.single_view_var.get()
                targets = [(active_view, cam_idx)]
        except ValueError:
            messagebox.showerror("Invalid camera index", "Enter camera indexes as non-negative integers (0, 1, etc.).")
            return

        self.stop_event.clear()
        self.output_queue = queue.Queue(maxsize=8)
        self.workers = {}
        for view, idx in targets:
            worker = CameraWorker(view, idx, self.output_queue, self.stop_event)
            self.workers[view] = worker
            worker.start()
        self.status_var.set("Starting camera(s)...")

    def stop_monitoring(self):
        if not self.workers:
            self.status_var.set("Monitoring is stopped.")
            return
        self.stop_event.set()
        self.workers = {}
        for view in ("SIDE", "FRONT"):
            self.preview_labels[view].configure(image="", text="Camera stopped")
            self.preview_labels[view].image = None
            self.detail_labels[view].configure(text="Stopped")
        self.status_var.set("Monitoring stopped.")

    def calibrate(self):
        if not self.workers:
            messagebox.showinfo("Start cameras first", "Click Start monitoring, wait until tracking, then calibrate.")
            return
        for worker in self.workers.values():
            if worker.analyzer:
                worker.request_calibration.set()
        self.status_var.set("Calibration requested. Sit comfortably and stay still for about 4 seconds.")

    def _poll(self):
        if self.closed:
            return
        while True:
            try:
                item = self.output_queue.get_nowait()
            except queue.Empty:
                break
            view = item.get("view")
            if item.get("error"):
                self.detail_labels[view].configure(text=item["error"])
                self.status_var.set(f"{view.title()} camera error: {item['error']}.")
                continue
            self.latest[view] = item
            frame = item["frame"]
            h, w = frame.shape[:2]
            # Keep the full camera image visible without stretching its aspect ratio.
            target_w = max(320, self.preview_labels[view].winfo_width() - 12)
            target_h = max(220, self.preview_labels[view].winfo_height() - 12)
            scale = min(target_w / w, target_h / h)
            frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            from PIL import Image, ImageTk
            image = ImageTk.PhotoImage(Image.fromarray(frame))
            self.preview_labels[view].configure(image=image, text="")
            self.preview_labels[view].image = image
            baseline_text = "calibrated" if item["baseline"] is not None else "not calibrated"
            feature_text = self._format_features(item["features"])
            reason = item["reason"] if item["bad"] else item["status"]
            self.detail_labels[view].configure(
                text=f"Tracking: {'yes' if item['good'] else 'no'}  |  Baseline: {baseline_text}\n"
                     f"Features: {feature_text}\nStatus: {reason}"
            )
            if item["calibrating"]:
                self.status_var.set(
                    f"{view.title()} calibration in progress ({item['calibration_count']} samples). Keep still."
                )
            elif item["baseline"] is not None and item["status"] == "Calibrated":
                self.status_var.set(f"{view.title()} view calibrated successfully.")

        self._update_alert_logic()
        self.root.after(50, self._poll)

    def _format_features(self, features):
        if not features:
            return "Waiting for reliable landmarks"
        return "  ".join(f"{k}: {v:.2f}" for k, v in features.items())

    def _update_alert_logic(self):
        now = time.monotonic()
        active_views = [self.latest.get(v) for v in self.workers.keys()]
        
        reliable = any(x and x.get("good") and x.get("baseline") is not None for x in active_views)
        bad = any(x and x.get("good") and x.get("baseline") is not None and x.get("bad") for x in active_views)
        reasons = []
        for x in active_views:
            if x and x.get("good") and x.get("bad"):
                reasons.append(f"{x['view']}: {x['reason']}")
        if not reliable:
            self.alert_state_started = None
            self.good_state_started = None
            return
        if bad:
            self.good_state_started = None
            if self.alert_state_started is None:
                self.alert_state_started = now
            if (now - self.alert_state_started >= ALERT_AFTER_SECONDS
                    and now - self.last_alert_time >= ALERT_COOLDOWN_SECONDS
                    and not self.alert_active):
                self._play_alert()
                self.last_alert_time = now
                self.alert_active = True
                self.status_var.set("Posture reminder: " + "; ".join(reasons) + ". Reset your position.")
        else:
            self.alert_state_started = None
            if self.good_state_started is None:
                self.good_state_started = now
            if now - self.good_state_started >= RESET_AFTER_SECONDS:
                self.alert_active = False
                self.status_var.set("Monitoring normally. No posture deviation detected.")

    def test_sound(self):
        if not SOUND_FILE.is_file():
            self.sound_status_var.set(f"Missing audio: {SOUND_FILE.name}")
            messagebox.showerror("Sound file not found",
                                 f"Keep {SOUND_FILE.name} in the same folder as posture_guard.py.")
            return
        self._play_alert()
        self.sound_status_var.set("Sound test played")

    def _play_alert(self):
        if not self.sound_enabled.get():
            return
        if not SOUND_FILE.is_file():
            self.sound_status_var.set("Alert WAV missing — check app folder")
            return

        def sound_task():
            try:
                if winsound is not None:
                    winsound.PlaySound(
                        str(SOUND_FILE),
                        winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
                    )
                else:
                    self.root.after(0, lambda: self.sound_status_var.set(
                        "Audio playback unavailable on this platform"))
            except Exception as exc:
                self.root.after(0, lambda: self.sound_status_var.set(
                    f"Sound error: {type(exc).__name__}"))
        threading.Thread(target=sound_task, daemon=True).start()

    def on_close(self):
        self.closed = True
        self.stop_event.set()
        self.root.destroy()


def main():
    root = tk.Tk()
    try:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("TButton", padding=(10, 6), font=("Segoe UI", 9, "bold"))
        style.configure("TLabel", font=("Segoe UI", 9))
        style.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"))
        style.configure("TCheckbutton", font=("Segoe UI", 9))
    except Exception:
        pass
    PostureGuardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()