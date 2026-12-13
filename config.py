# config.py - all project settings live here

# ---------- Camera ----------
CAMERA_INDEX = 0          # 0 = default camera
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
MIRROR = True             # selfie-style mirror view

# ---------- Hand Tracking ----------
MAX_HANDS = 2             # 3D mode needs two hands (rotate + zoom)
DETECTION_CONF = 0.7
TRACKING_CONF = 0.7

# ---------- Air Writing ----------
NEON_COLOR = (255, 90, 255)    # BGR pink
CORE_COLOR = (255, 230, 255)
LINE_THICKNESS = 9
SMOOTHING = 0.65               # 0 = no smoothing, 1 = very heavy smoothing
GLOW_BLUR = 31                 # must be an odd number
MIN_THICKNESS = 4
MAX_THICKNESS = 24

# ---------- Neon Colors (BGR) ----------
COLORS = [
    ("PINK",   (255, 90, 255)),
    ("CYAN",   (255, 230, 60)),
    ("GREEN",  (120, 255, 80)),
    ("YELLOW", (60, 240, 255)),
    ("ORANGE", (40, 140, 255)),
    ("WHITE",  (255, 255, 255)),
]

# ---------- Eraser ----------
ERASER_RADIUS = 38        # size of the finger eraser (pixels)
PALM_ERASE_HOLD = 1.0     # how long to hold an open palm to erase all (seconds)

# ---------- Dwell Menu (compact size) ----------
DWELL_TIME = 3.0          # how long to hold a finger on a button (seconds)
PANEL_WIDTH = 120
PANEL_MARGIN = 10
PANEL_TOP = 64
BUTTON_HEIGHT = 34
BUTTON_GAP = 5

# ---------- 3D Viewer ----------
MODELS_DIR = "assets/models"
MIN_ZOOM = 0.5
MAX_ZOOM = 8.0

# ---------- 3D Renderer ----------
BASE_DISTANCE = 3.0       # camera distance from the model at zoom 1.0
FOCAL_SCALE = 1.2         # bigger = more zoomed-in view
NEAR_PLANE = 0.05         # triangles closer than this are clipped

# ---------- AI 3D Model Generator ----------
GENERATED_DIR = "assets/generated"   # cached AI models are saved here
AI_TIMEOUT = 120          # seconds to wait for one AI reply
MAX_PARTS = 60            # max primitive parts the AI may use per model
PROMPT_DWELL = 1.2        # seconds to hold a finger on the AI text box / GO
PROMPT_MAX_LEN = 40       # max characters in the model name

# ---------- Gestures ----------
PINCH_THRESHOLD = 0.30    # thumb-index distance / palm size that counts as a pinch

# ---------- Modes ----------
MODE_WRITE = "write"
MODE_3D = "3d"
DEFAULT_MODE = MODE_WRITE

# ---------- Keys ----------
KEY_QUIT = "q"
KEY_CLEAR = "n"
KEY_UNDO = "z"
KEY_SAVE = "s"
KEY_SWITCH_MODE = "m"

# ---------- Folders ----------
OUTPUT_DIR = "outputs"
