# 🖱️ Gesture Control System

Control your mouse cursor with your hand using a webcam — no hardware required.

---

## How It Works

```
Webcam Frame
     │
     ▼
MediaPipe Hands ──► 21 hand landmarks (x, y, z)
     │
     ├─► Landmark 8 (Index Fingertip) ──► remap to screen coords ──► moveTo()
     │
     └─► Distance(Landmark 4, Landmark 8) ──► pinch < threshold ──► click()
```

### Step-by-step

**1. Hand Detection**
MediaPipe's `Hands` model detects the hand in each webcam frame and returns 21 landmarks. Each landmark is a normalized `(x, y, z)` coordinate in the range `[0, 1]` relative to the frame dimensions.

**2. Cursor Movement**
The `INDEX_FINGER_TIP` (landmark 8) position is remapped from the *active zone* (central 70% of the frame) to the full screen resolution. Moving your index finger moves the cursor.

**3. Exponential Smoothing**
Raw landmark positions are jittery due to hand tremors and frame-rate noise. A smoothing filter blends the new position with the previous one:
```
smooth = 0.18 × new_pos + 0.82 × previous_pos
```
Lower smoothing → less latency but more jitter. Tune `SMOOTHING` in `main.py`.

**4. Click Gesture (Pinch)**
The Euclidean distance between the `THUMB_TIP` (landmark 4) and `INDEX_FINGER_TIP` (landmark 8) is computed each frame. When the distance drops below `CLICK_THRESHOLD` (default `0.045`), a left click is triggered. A 400ms cooldown prevents double-clicks.

---

## MediaPipe Hand Landmarks

```
                  8   12  16  20
                  |   |   |   |
              7   |  11  15  19
              |   |   |   |   |
          6   |  10  14  18
          |   |   |   |   |
      5   9  13  17
       \  |   |   |
        4 |   |   |
         \|   |   |
    3     |   |   |
     \    |   |   |
      2   |   |   |
       \__|___|___|
            0 (WRIST)
```

Key landmarks used:
- `4` — THUMB_TIP
- `8` — INDEX_FINGER_TIP (cursor control)

---

## Installation

```bash
git clone https://github.com/yourname/gesture-control-system.git
cd gesture-control-system

python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

> **macOS**: Grant Terminal/Python access to the camera in System Settings → Privacy & Security → Camera.
> **Linux**: You may need `sudo apt-get install python3-tk` for PyAutoGUI's screen size detection.

---

## Run

```bash
python main.py
```

---

## Controls

| Gesture | Action |
|---|---|
| Move index finger | Move cursor |
| Pinch index + thumb | Left click |
| Press `Q` | Quit |

---

## Configuration

All tunable parameters are at the top of `main.py`:

| Variable | Default | Effect |
|---|---|---|
| `FRAME_REDUCTION` | `0.7` | Active zone size. Smaller = less wrist movement needed. |
| `SMOOTHING` | `0.18` | Cursor smoothing. Lower = smoother, more latency. |
| `CLICK_THRESHOLD` | `0.045` | Pinch sensitivity. Lower = harder to trigger. |
| `CLICK_COOLDOWN` | `0.4` | Seconds between clicks (debounce). |
| `CAMERA_INDEX` | `0` | Webcam device index. |

---

## Tech Stack

| Library | Role |
|---|---|
| OpenCV | Webcam capture, frame rendering, HUD overlay |
| MediaPipe | Real-time hand landmark detection (21 points) |
| PyAutoGUI | OS-level mouse movement and click |
| NumPy | Frame array operations |

---

## Extending

- **Right-click**: detect a different pinch (e.g. middle finger + thumb)
- **Scroll**: track two fingers and compute vertical delta
- **Drag**: hold pinch and move — set `pyautogui.mouseDown()` / `mouseUp()`
- **Multi-gesture**: check finger extension state (compare TIP vs PIP y-coordinate) to detect open/closed fingers
