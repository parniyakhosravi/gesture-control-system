"""
Gesture Control System
======================
Controls the mouse cursor using hand gestures detected via webcam.

HOW IT WORKS (overview):
  1. MediaPipe detects 21 hand landmarks in each webcam frame.
  2. We track the INDEX FINGERTIP (landmark 8) to move the cursor.
  3. We measure the distance between the INDEX FINGERTIP and THUMB TIP (landmark 4).
     - When those two tips are close together → click gesture.
  4. The webcam coordinate space (0–1 normalized) is mapped to the screen resolution.

LANDMARK INDEX REFERENCE (MediaPipe Hand):
  0  = WRIST
  4  = THUMB_TIP
  8  = INDEX_FINGER_TIP
  12 = MIDDLE_FINGER_TIP
  16 = RING_FINGER_TIP
  20 = PINKY_TIP
  (Each finger has 4 landmarks: MCP → PIP → DIP → TIP)
"""

import math
import time

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

# ── Safety & smoothing configuration ─────────────────────────────────────────

# PyAutoGUI's failsafe: moving mouse to top-left corner raises an exception.
# Disable it so rapid movements don't accidentally abort the program.
pyautogui.FAIL_SAFE = False

# Pause between PyAutoGUI calls (seconds). Keeps the OS from dropping events.
pyautogui.PAUSE = 0.0

CAMERA_INDEX = 0

# How much of the webcam frame (center crop) maps to the full screen.
# 0.7 means we use the central 70% of the frame as the active control region.
# Smaller value → less wrist movement needed to reach screen edges.
FRAME_REDUCTION = 0.7   # fraction of frame used as active zone

# Exponential smoothing factor for cursor movement (0 < α ≤ 1).
# Lower value → smoother but more latency.
# Higher value → more responsive but jittery.
SMOOTHING = 0.18

# Distance threshold (in normalized landmark units) below which a
# pinch between index finger and thumb is registered as a click.
CLICK_THRESHOLD = 0.045

# Minimum seconds between consecutive clicks (debounce).
CLICK_COOLDOWN = 0.4


# ── MediaPipe setup ───────────────────────────────────────────────────────────

# mp.solutions.hands provides the Hand landmark detector.
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_draw_styles = mp.solutions.drawing_styles

hands_detector = mp_hands.Hands(
    static_image_mode=False,   # treat input as a video stream
    max_num_hands=1,           # track only one hand for simplicity
    min_detection_confidence=0.75,
    min_tracking_confidence=0.65,
)


# ── Screen dimensions ─────────────────────────────────────────────────────────

SCREEN_W, SCREEN_H = pyautogui.size()


# ── Helper: Euclidean distance between two landmarks ─────────────────────────

def landmark_distance(lm_a, lm_b) -> float:
    """
    Compute Euclidean distance between two MediaPipe NormalizedLandmark objects.
    Coordinates are in the range [0, 1] relative to the image dimensions.
    """
    return math.hypot(lm_a.x - lm_b.x, lm_a.y - lm_b.y)


# ── Helper: map a value from one range to another ────────────────────────────

def remap(value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
    value = max(in_min, min(in_max, value))   # clamp to input range
    return (value - in_min) / (in_max - in_min) * (out_max - out_min) + out_min


# ── Visual overlay helpers ────────────────────────────────────────────────────

def draw_active_zone(frame: np.ndarray, reduction: float) -> None:
    """
    Draw the active control rectangle on the frame so the user can see
    which part of the camera view maps to the full screen.
    """
    h, w = frame.shape[:2]
    margin_x = int(w * (1 - reduction) / 2)
    margin_y = int(h * (1 - reduction) / 2)
    cv2.rectangle(
        frame,
        (margin_x, margin_y),
        (w - margin_x, h - margin_y),
        (100, 220, 100), 2,
    )
    cv2.putText(
        frame, "Active Zone",
        (margin_x + 6, margin_y - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 220, 100), 1,
    )


def draw_hud(
    frame: np.ndarray,
    cursor_x: int,
    cursor_y: int,
    pinch_dist: float,
    is_clicking: bool,
) -> None:
    """Render HUD information onto the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent dark bar at the bottom
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 70), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, f"Cursor: ({cursor_x}, {cursor_y})",
                (10, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, f"Pinch: {pinch_dist:.3f}  (threshold {CLICK_THRESHOLD:.3f})",
                (10, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    status_text = "CLICK!" if is_clicking else "Move"
    status_color = (80, 255, 80) if is_clicking else (200, 200, 200)
    cv2.putText(frame, status_text,
                (w - 100, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    cv2.putText(frame, "Q: quit", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1)


# ── Main control loop ─────────────────────────────────────────────────────────

def run() -> None:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {CAMERA_INDEX}")

    # Mirror the frame horizontally so movements feel natural (like a mirror).
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Smoothed cursor position — initialized to screen center.
    smooth_x: float = SCREEN_W / 2
    smooth_y: float = SCREEN_H / 2

    last_click_time: float = 0.0
    is_clicking: bool = False

    print("[INFO] Gesture Control running. Show your right hand. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip horizontally for a mirror effect.
        frame = cv2.flip(frame, 1)
        frame_h, frame_w = frame.shape[:2]

        # Convert BGR → RGB because MediaPipe expects RGB input.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame through the MediaPipe Hands model.
        # `results.multi_hand_landmarks` is a list of detected hands,
        # each containing 21 NormalizedLandmark objects (x, y, z in [0,1]).
        results = hands_detector.process(rgb)

        draw_active_zone(frame, FRAME_REDUCTION)

        pinch_dist: float = 1.0   # large default → no click

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]

            # ── Draw the hand skeleton ────────────────────────────────────────
            mp_draw.draw_landmarks(
                frame, hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_draw_styles.get_default_hand_landmarks_style(),
                mp_draw_styles.get_default_hand_connections_style(),
            )

            # ── Extract key landmarks ─────────────────────────────────────────
            # landmark[8]  → INDEX_FINGER_TIP  (controls cursor position)
            # landmark[4]  → THUMB_TIP          (used for click detection)
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]

            # ── Map index fingertip to screen coordinates ─────────────────────
            #
            # The active zone is a centered sub-region of the frame.
            # index_tip.x and index_tip.y are normalized (0 to 1).
            # We remap them from the active zone range → full screen range.
            #
            # Example: if FRAME_REDUCTION = 0.7
            #   active zone x: [0.15, 0.85]  →  screen x: [0, SCREEN_W]
            #   active zone y: [0.15, 0.85]  →  screen y: [0, SCREEN_H]

            margin = (1 - FRAME_REDUCTION) / 2
            raw_x = remap(index_tip.x, margin, 1 - margin, 0, SCREEN_W)
            raw_y = remap(index_tip.y, margin, 1 - margin, 0, SCREEN_H)

            # ── Exponential smoothing ─────────────────────────────────────────
            #
            # Instead of teleporting the cursor on every frame, we blend
            # the new position with the previous smoothed position:
            #   smooth = α × new + (1 - α) × previous
            #
            # This reduces jitter caused by minor hand tremors.
            smooth_x = SMOOTHING * raw_x + (1 - SMOOTHING) * smooth_x
            smooth_y = SMOOTHING * raw_y + (1 - SMOOTHING) * smooth_y

            cursor_x = int(smooth_x)
            cursor_y = int(smooth_y)

            # Move the OS cursor. moveTo is absolute (not relative).
            pyautogui.moveTo(cursor_x, cursor_y)

            # ── Click detection (pinch gesture) ───────────────────────────────
            #
            # We compute the Euclidean distance between the INDEX_FINGER_TIP
            # and THUMB_TIP in normalized landmark space.
            #
            # When the user "pinches" (brings them together), the distance
            # drops below CLICK_THRESHOLD and we fire a left click.
            #
            # A cooldown prevents a single pinch from registering many clicks.
            pinch_dist = landmark_distance(index_tip, thumb_tip)

            now = time.time()
            if pinch_dist < CLICK_THRESHOLD and (now - last_click_time) > CLICK_COOLDOWN:
                pyautogui.click()
                last_click_time = now
                is_clicking = True
            else:
                is_clicking = False

            # ── Highlight the two fingertips ──────────────────────────────────
            ix = int(index_tip.x * frame_w)
            iy = int(index_tip.y * frame_h)
            tx = int(thumb_tip.x * frame_w)
            ty = int(thumb_tip.y * frame_h)

            cv2.circle(frame, (ix, iy), 10, (0, 255, 100), -1)   # index tip
            cv2.circle(frame, (tx, ty), 10, (255, 100, 0), -1)   # thumb tip

            pinch_color = (80, 80, 255) if is_clicking else (200, 200, 200)
            cv2.line(frame, (ix, iy), (tx, ty), pinch_color, 2)

            draw_hud(frame, cursor_x, cursor_y, pinch_dist, is_clicking)

        else:
            # No hand detected — show a prompt.
            cv2.putText(
                frame, "No hand detected — show your hand",
                (int(frame_w * 0.08), int(frame_h * 0.5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 255), 2,
            )

        cv2.imshow("Gesture Control System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()
    print("[INFO] Gesture Control stopped.")


if __name__ == "__main__":
    run()
