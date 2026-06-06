import cv2
import mediapipe as mp
import webbrowser
import subprocess
import os
import urllib.request

# ============================================================
# HAND GESTURE BROWSER CONTROLLER
# Controls browser tabs using hand gestures via webcam.
# 1 finger = Claude | 2 = ChatGPT | 3 = Gemini
# 4 = LinkedIn | 5 = YouTube | Fist = Close All Browsers
# ============================================================

# --- Model Setup ---
# Download the MediaPipe hand landmark model if not already present
MODEL_PATH = 'hand_landmarker.task'
MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task'

if not os.path.exists(MODEL_PATH):
    print("Downloading hand landmark model, please wait...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Download complete!")

# --- Configuration ---
# Map finger counts to URLs (customize these as needed)
URLS = {
    "1": "https://claude.ai",
    "2": "https://chat.openai.com",
    "3": "https://gemini.google.com",
    "4": "https://www.linkedin.com",
    "5": "https://youtube.com"
}

# Map gestures to display labels and their colors (BGR format)
LABELS = {
    "1": ("Opening Claude!",    (255, 0, 255)),
    "2": ("Opening ChatGPT!",   (0, 255, 0)),
    "3": ("Opening Gemini!",    (0, 200, 255)),
    "4": ("Opening LinkedIn!",  (255, 150, 0)),
    "5": ("Opening YouTube!",   (0, 0, 255)),
    "fist": ("Closing All!",    (0, 0, 255))
}

# Number of consecutive frames a gesture must be held to trigger an action
# Prevents accidental triggers from brief hand movements
HOLD_FRAMES = 20

# --- MediaPipe Initialization ---
# Set up the hand landmark detector in single-image mode
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1  # Track only one hand for simplicity
)
landmarker = HandLandmarker.create_from_options(options)


# --- Helper Functions ---

def fingers_up(landmarks, w, h):
    """
    Determines which fingers are extended based on hand landmarks.

    Args:
        landmarks: List of hand landmark objects from MediaPipe.
        w (int): Frame width in pixels.
        h (int): Frame height in pixels.

    Returns:
        tuple: (finger_count, thumb_up)
            - finger_count (int): Number of non-thumb fingers extended (0-4).
            - thumb_up (int): 1 if thumb is extended, 0 otherwise.
    """
    # Convert normalized landmark coordinates to pixel positions
    lm = [[int(l.x * w), int(l.y * h)] for l in landmarks]

    fingers = []

    # Thumb: compare x-axis position of tip vs joint (works for mirrored/left hand)
    fingers.append(1 if lm[4][0] < lm[3][0] else 0)

    # Other fingers: tip y-position above second joint means finger is up
    for tip in [8, 12, 16, 20]:
        fingers.append(1 if lm[tip][1] < lm[tip - 2][1] else 0)

    return sum(fingers[1:]), fingers[0]  # (non-thumb count, thumb state)


def close_all_browsers():
    """
    Force-closes common browsers on Windows using PowerShell.
    Silently ignores errors if a browser is not running.
    """
    browsers = ['chrome', 'msedge', 'firefox', 'opera']
    for name in browsers:
        subprocess.run(
            ['powershell', '-Command',
             f'Stop-Process -Name {name} -Force -ErrorAction SilentlyContinue'],
            capture_output=True
        )


# --- Webcam Setup ---
cap = cv2.VideoCapture(0)  # 0 = default webcam

# Create window and keep it always on top for visibility
cv2.namedWindow("TD's Hand Gesture Control")
cv2.setWindowProperty("TD's Hand Gesture Control", cv2.WND_PROP_TOPMOST, 1)

# --- Gesture State Tracking ---
gesture_hold = 0       # Counts how many frames current gesture has been held
current_gesture = ""   # The gesture detected in the current frame
last_triggered = ""    # Prevents the same gesture from firing repeatedly

# ============================================================
# MAIN LOOP
# ============================================================
while True:
    success, img = cap.read()
    if not success:
        break

    # Flip horizontally for a natural mirror-view experience
    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    # Convert frame to RGB as required by MediaPipe
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    # Run hand landmark detection on the current frame
    result = landmarker.detect(mp_image)

    # Display gesture guide at the top of the frame
    cv2.putText(img, '1=Claude 2=ChatGPT 3=Gemini 4=LinkedIn 5=YouTube Fist=CloseAll',
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    if result.hand_landmarks:
        for hand in result.hand_landmarks:

            # Draw a dot on each detected landmark point
            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(img, (cx, cy), 5, (0, 255, 0), cv2.FILLED)

            # Determine how many fingers are raised
            finger_count, thumb = fingers_up(hand, w, h)

            # Classify gesture: fist if no fingers up, otherwise use finger count
            gesture = "fist" if (finger_count == 0 and thumb == 0) else str(finger_count)

            # Display live finger and gesture info on screen
            cv2.putText(img, f'Fingers: {finger_count} | Gesture: {gesture}',
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Update gesture hold counter
            if gesture == current_gesture:
                gesture_hold += 1
            else:
                # Reset if gesture has changed
                current_gesture = gesture
                gesture_hold = 0
                last_triggered = ""

            # Trigger action only after gesture is held for HOLD_FRAMES frames
            # and hasn't already been triggered for this gesture
            if gesture_hold == HOLD_FRAMES and last_triggered != gesture:
                last_triggered = gesture

                if gesture in URLS:
                    webbrowser.open_new_tab(URLS[gesture])
                elif gesture == "fist":
                    close_all_browsers()

            # Show action label on screen once gesture is confirmed
            if gesture in LABELS and gesture_hold >= HOLD_FRAMES:
                text, color = LABELS[gesture]
                cv2.putText(img, text, (130, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    else:
        # No hand detected — reset all gesture state
        gesture_hold = 0
        current_gesture = ""
        last_triggered = ""

    cv2.imshow("TD's Hand Gesture Control", img)

    # Press 'q' to quit the application
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
cap.release()
cv2.destroyAllWindows()