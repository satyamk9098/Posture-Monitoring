# PostureGuard AI — Studio Prototype 1.2

A Windows desktop ergonomic reminder prototype using OpenCV, MediaPipe Pose and Tkinter.
Camera frames are processed locally; this app does not record or upload video.

## What changed in 1.2
- Cleaner, larger desktop layout with clearer controls and status information.
- Camera preview scales to the available panel while preserving its aspect ratio.
- Landmark-derived measurements are smoothed to reduce frame-to-frame jitter.
- Calibration requests are sent safely between the UI and camera worker.
- Alert audio is resolved relative to the application file, not the terminal's current folder.
- Added a **Test sound** button and clearer missing-audio/error status.
- Camera requests a higher preview resolution and a small capture buffer where supported.

## Setup (Windows)
Use 64-bit Python 3.11. Place these files together in one folder:
- `posture_guard_v1_2.py`
- `vandal.wav`
- `requirements.txt`

Open Command Prompt in that folder and run:

```bat
py -3.11 -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python posture_guard_v1_2.py
```

## Use
1. Choose **Single** for one webcam or **Dual** for two separate cameras.
2. Set camera indexes (often 0 for the built-in/first camera, 1 for the next).
3. Click **Start** and wait for the tracking status to become ready.
4. Sit in a comfortable, ordinary position and click **Calibrate**. Stay reasonably still while samples are collected.
5. Use **Test sound** to verify Windows audio playback before relying on reminders.
6. Enable **Sound alerts** and continue normal work. A reminder is issued only after a measured deviation persists.
7. Click **Stop** to release the camera.

## Accuracy notes
This remains an experimental ergonomic reminder, not a medical or diagnostic system. It estimates 2D landmarks, so camera angle, distance, lighting, occlusion, clothing and the pose model can all affect results. Front view needs the face/ears and both shoulders visible; side view additionally needs hips. Two simultaneous views require two distinct camera devices.

The smoothing added in 1.2 reduces brief landmark jitter; it does not make pose estimation infallible. Reposition the camera and recalibrate if tracking is unstable. Thresholds are prototype starting values and need testing across camera setups and people.

## Audio troubleshooting
Keep `vandal.wav` beside `posture_guard_v1_2.py`. Use **Test sound**. On Windows, playback uses the built-in `winsound` module. Check Windows output device and volume if the test status says it played but no sound is audible.

## Privacy
Frames are processed locally and are not saved or uploaded by this prototype. No video recording or posture history is implemented.
