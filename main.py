# main.py - HandWall: air writing + eraser + 3D viewer + AI model generator (full screen)

import os
import math
import time
import queue
import numpy as np
import cv2
import config
from core.camera import Camera
from core.hand_tracker import HandTracker, Hand
from core import gestures
from modules.air_writing.neon_writer import NeonWriter
from modules.viewer3d.model_loader import load_model, sample_model, list_models
from modules.viewer3d.renderer import Renderer
from modules.viewer3d.controller import Controller
from ai.model_generator import ModelGenerator, slugify
from ui.overlay import Overlay
from ui.menu import Menu, spec
from ui.textbox import PromptBox
from ui import theme as T

SAMPLE = "sample"
MAX_MODEL_BUTTONS = 6
WINDOW = "HandWall"


class Pointer:
    """Smoothed fingertip cursor plus the current gesture."""

    def __init__(self):
        self.pt = None

    def update(self, hand):
        if hand is None:
            self.pt = None
            return None, gestures.NONE
        raw = np.array(hand.px(Hand.INDEX_TIP), dtype=float)
        s = config.SMOOTHING
        self.pt = raw if self.pt is None else s * self.pt + (1 - s) * raw
        return (int(self.pt[0]), int(self.pt[1])), gestures.detect(hand)


class HandWallApp:
    def __init__(self):
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        self.cam = Camera()
        self.tracker = HandTracker()
        self.overlay = Overlay()
        self.pointer = Pointer()
        self.gen = ModelGenerator()

        self.commands = queue.Queue()     # other code (e.g. an AI assistant) can push commands here

        self.mode = config.DEFAULT_MODE
        self.running = True
        self.fullscreen = True
        self.fps = 0.0
        self.dt = 0.033

        self.writer = self.renderer = self.controller = self.menu = self.prompt = None
        self.prompt_status = "e.g. dragon, car, human heart"

        self.tool = "pen"                 # "pen" or "eraser"
        self.palm_hold = 0.0
        self.palm_locked = False

        self.color_idx = 0
        self.auto_rotate = False
        self.show_camera = True
        self.save_requested = False

        self.generated = {}               # "ai:name" -> LoadedModel
        self.model_key = SAMPLE
        self.model = sample_model()

    def _init_size(self, frame):
        h, w = frame.shape[:2]
        self.writer = NeonWriter(w, h)
        self.renderer = Renderer(w, h)
        self.controller = Controller(self.renderer)
        self.menu = Menu(w, h)

        box_w = 236
        box_y = config.PANEL_TOP + MAX_MODEL_BUTTONS * (config.BUTTON_HEIGHT + config.BUTTON_GAP) + 36
        self.prompt = PromptBox(w - config.PANEL_MARGIN - box_w, box_y, box_w)
        self.rebuild_menu()

    # ---------- Full screen ----------
    def _apply_fullscreen(self):
        flag = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, flag)

    # ---------- Models list ----------
    def _entries(self):
        """[(key, label)]: the sample, then AI models (newest first), then files."""
        entries = [(SAMPLE, "SAMPLE")]
        for key, m in reversed(list(self.generated.items())):
            entries.append((key, m.name[:9].upper()))
        for f in list_models():
            entries.append((f, os.path.splitext(f)[0][:9].upper()))
        return entries

    # ---------- Menu ----------
    def rebuild_menu(self):
        if self.menu is None:
            return
        if self.mode == config.MODE_WRITE:
            left = [
                spec("3D MODE", {"action": "SWITCH_MODE", "mode": "3d"}, icon="cube"),
                spec("ERASER", {"action": "TOOL", "tool": "toggle"}, icon="eraser",
                     active=(self.tool == "eraser")),
                spec("UNDO", {"action": "UNDO"}, icon="undo"),
                spec("CLEAR", {"action": "CLEAR"}, icon="trash"),
                spec("SAVE", {"action": "SAVE"}, icon="save"),
                spec("THICK +", {"action": "THICKNESS", "delta": 2}, dwell=1.0,
                     repeat=True, icon="plus"),
                spec("THICK -", {"action": "THICKNESS", "delta": -2}, dwell=1.0,
                     repeat=True, icon="minus"),
            ]
            right = [
                spec("", {"action": "COLOR", "index": i}, color=c,
                     active=(i == self.color_idx and self.tool == "pen"))
                for i, (_, c) in enumerate(config.COLORS)
            ]
            self.menu.build(left, right, "TOOLS", "NEON COLORS")
        else:
            left = [
                spec("WRITE MODE", {"action": "SWITCH_MODE", "mode": "write"}, icon="pen"),
                spec("RESET VIEW", {"action": "RESET_VIEW"}, icon="cycle"),
                spec("ZOOM +", {"action": "ZOOM", "factor": 1.15}, dwell=0.8,
                     repeat=True, icon="plus"),
                spec("ZOOM -", {"action": "ZOOM", "factor": 1 / 1.15}, dwell=0.8,
                     repeat=True, icon="minus"),
                spec("AUTO ROTATE", {"action": "AUTO_ROTATE"}, icon="cycle",
                     active=self.auto_rotate),
                spec("CAMERA BG", {"action": "CAMERA_BG"}, icon="camera",
                     active=self.show_camera),
                spec("SAVE", {"action": "SAVE"}, icon="save"),
            ]
            right = [
                spec(label, {"action": "LOAD_MODEL", "name": key},
                     icon="cube", active=(key == self.model_key))
                for key, label in self._entries()[:MAX_MODEL_BUTTONS]
            ]
            self.menu.build(left, right, "VIEW", "MODELS")

    # ---------- Commands (menu, keyboard and external code all use these) ----------
    def send(self, cmd):
        """Queue a command from outside, e.g. {"action": "ZOOM", "factor": 1.5}."""
        self.commands.put(cmd)

    def _drain_commands(self):
        while True:
            try:
                cmd = self.commands.get_nowait()
            except queue.Empty:
                break
            self._run(cmd)

    def _run(self, cmd):
        try:
            msg = self.handle_command(cmd)
        except Exception as e:
            msg = f"Error: {e}"
        if msg:
            self.overlay.toast(msg)
            print("[Cmd]", cmd, "->", msg)

    def handle_command(self, cmd):
        action = str(cmd.get("action", "")).upper()

        if action == "SWITCH_MODE":
            mode = cmd.get("mode", "toggle")
            if mode == "toggle":
                mode = config.MODE_3D if self.mode == config.MODE_WRITE else config.MODE_WRITE
            self.set_mode(mode)
            return f"Mode: {self.mode.upper()}"

        if action == "LOAD_MODEL":
            self.set_model(cmd["name"])
            self.set_mode(config.MODE_3D)
            return f"Model: {self.model.name}"

        if action == "GENERATE":
            return self.start_generation(str(cmd.get("name", "")))

        if action == "RESET_VIEW":
            self.renderer.reset()
            return "View reset"

        if action == "ZOOM":
            self.renderer.zoom_by(float(cmd.get("factor", 1.2)))
            return f"Zoom {self.renderer.zoom:.2f}x"

        if action == "ROTATE":
            self.renderer.rotate(math.radians(float(cmd.get("yaw", 0))),
                                 math.radians(float(cmd.get("pitch", 0))))
            return "Rotated"

        if action == "AUTO_ROTATE":
            self.auto_rotate = not self.auto_rotate
            self.rebuild_menu()
            return f"Auto rotate {'ON' if self.auto_rotate else 'OFF'}"

        if action == "CAMERA_BG":
            self.show_camera = not self.show_camera
            self.rebuild_menu()
            return f"Camera background {'ON' if self.show_camera else 'OFF'}"

        if action == "TOOL":
            t = cmd.get("tool", "toggle")
            if t == "toggle":
                t = "eraser" if self.tool == "pen" else "pen"
            self.tool = t
            self.rebuild_menu()
            return f"Tool: {self.tool.upper()}"

        if action == "COLOR":
            idx = int(cmd.get("index", 0)) % len(config.COLORS)
            name, color = config.COLORS[idx]
            self.color_idx = idx
            self.tool = "pen"
            self.writer.set_color(color)
            self.rebuild_menu()
            return f"Color: {name}"

        if action == "THICKNESS":
            t = self.writer.change_thickness(int(cmd.get("delta", 2)))
            return f"Thickness {t}"

        if action == "UNDO":
            self.writer.undo()
            return "Undo"

        if action == "CLEAR":
            self.writer.clear()
            return "Cleared"

        if action == "SAVE":
            self.save_requested = True
            return None

        if action == "FULLSCREEN":
            self.fullscreen = not self.fullscreen
            self._apply_fullscreen()
            return None

        if action == "QUIT":
            self.running = False
            return "Bye"

        return f"Unknown command: {action}"

    # ---------- AI model ----------
    def start_generation(self, name):
        name = " ".join(name.split())[:config.PROMPT_MAX_LEN]
        if not name:
            return "Type a name first"
        if self.gen.busy:
            return "Another model is still being built..."
        if self.mode != config.MODE_3D:
            self.set_mode(config.MODE_3D)
        self.gen.request(name)
        self.prompt_status = f"Thinking: {name}"
        return None

    def _submit_prompt(self):
        name = self.prompt.take()
        if not name:
            self.overlay.toast("Type a name first")
            return
        self._run({"action": "GENERATE", "name": name})

    def _poll_ai(self):
        res = self.gen.poll()
        if not res:
            return
        name, model, err = res
        if err:
            print("[AI] Error:", err)
            self.prompt_status = "Error: " + err
            self.overlay.toast("AI error (see the text under the box)")
            return
        key = "ai:" + slugify(name)
        self.generated.pop(key, None)
        self.generated[key] = model
        self.set_mode(config.MODE_3D)
        self.set_model(key)
        self.prompt_status = f"Ready: {name} ({model.triangle_count} triangles)"
        self.overlay.toast(f"Model ready: {name}")

    def _draw_busy(self, out):
        h, w = out.shape[:2]
        what = self.gen.status or "AI IS THINKING"
        text = f"{what.upper()}: {self.gen.name[:18]}   {self.gen.elapsed:.0f}s"
        tw, _ = T.text_size(text, 0.5, 1)
        pw = tw + 70
        x, y = (w - pw) // 2, 48
        T.fill_rr(out, x, y, pw, 38, 16, T.PANEL, 0.88)
        T.stroke_rr(out, x, y, pw, 38, 16, T.ACCENT, 1)
        ang = int(time.time() * 360) % 360
        cv2.ellipse(out, (x + 24, y + 19), (9, 9), ang, 0, 260, T.ACCENT, 3, cv2.LINE_AA)
        T.put(out, text, x + 44, y + 25, 0.5, T.TEXT, 1)

    # ---------- State changes ----------
    def set_mode(self, mode):
        if mode not in (config.MODE_WRITE, config.MODE_3D):
            raise ValueError(f"Invalid mode: {mode}")
        self.mode = mode
        self.palm_hold = 0.0
        if self.prompt:
            self.prompt.focused = False
        if self.controller:
            self.controller.motion.reset()
            self.controller.prev_dist = None
        self.rebuild_menu()

    def set_model(self, name):
        if name == SAMPLE:
            model = sample_model()
        elif name in self.generated:
            model = self.generated[name]
        else:
            model = load_model(name)
        self.model = model
        self.model_key = name
        if self.renderer:
            self.renderer.reset()
        self.rebuild_menu()

    def cycle_model(self, step):
        keys = [k for k, _ in self._entries()]
        i = keys.index(self.model_key) if self.model_key in keys else 0
        self.set_model(keys[(i + step) % len(keys)])
        self.overlay.toast(f"Model: {self.model.name}")

    # ---------- Info ----------
    def _hint(self):
        if self.mode == config.MODE_WRITE:
            return (f"INDEX: WRITE   |   PEACE SIGN: MOVE   |   OPEN PALM {config.PALM_ERASE_HOLD:.0f}s: ERASE ALL"
                    f"   |   FINGER ON BOX {config.DWELL_TIME:.0f}s: SELECT")
        return ("PINCH/FIST: ROTATE   |   2 HANDS: ZOOM   |   "
                "T: TYPE AI MODEL NAME, ENTER: BUILD")

    def _chips(self):
        if self.mode == config.MODE_WRITE:
            chips = [("ERASER" if self.tool == "eraser" else "PEN", None)]
            if self.tool == "pen":
                name, col = config.COLORS[self.color_idx]
                chips.append((name, col))
            chips.append((f"{self.writer.thickness}px", None))
            return chips
        chips = [(self.model.name[:16], None), (f"{self.renderer.zoom:.1f}x", None)]
        if self.auto_rotate:
            chips.append(("AUTO", None))
        return chips

    # ---------- Frame ----------
    def _palm_erase(self, hand, g, out):
        """Holding an open palm erases everything that was written."""
        if hand is not None and g == gestures.OPEN and self.writer.has_content():
            if not self.palm_locked:
                self.palm_hold += self.dt
                if self.palm_hold >= config.PALM_ERASE_HOLD:
                    self.writer.clear()
                    self.overlay.toast("Erased")
                    self.palm_hold = 0.0
                    self.palm_locked = True
        else:
            self.palm_hold = 0.0
            if g != gestures.OPEN:
                self.palm_locked = False

        if self.palm_hold > 0 and hand is not None:
            pc = gestures.palm_center(hand)
            c = (int(pc[0] * self.writer.w), int(pc[1] * self.writer.h))
            p = min(self.palm_hold / config.PALM_ERASE_HOLD, 1.0)
            cv2.circle(out, c, 62, (70, 70, 70), 5, cv2.LINE_AA)
            cv2.ellipse(out, c, (62, 62), -90, 0, int(360 * p), T.DANGER, 8, cv2.LINE_AA)
            T.put_center(out, "ERASING", c[0], c[1], 0.6, T.TEXT, 1)

    def step(self):
        frame = self.cam.read()
        if frame is None:
            return None
        if self.writer is None:
            self._init_size(frame)

        self._drain_commands()
        self._poll_ai()
        hands = self.tracker.process(frame)
        hand = hands[0] if hands else None

        tip, g = self.pointer.update(hand)
        pointing = tip is not None and g in (gestures.WRITE, gestures.PAUSE)
        ptr = tip if pointing else None

        action = self.menu.update(ptr, self.dt)
        if action:
            self._run(action)

        if self.mode == config.MODE_3D:
            if self.prompt.update(ptr, self.dt) == "submit":
                self._submit_prompt()

        pmode = "idle"
        if self.mode == config.MODE_WRITE:
            in_panel = self.menu.in_panel(tip) if tip else False
            writing = False
            erase_active = False

            if pointing and g == gestures.WRITE and not in_panel:
                if self.tool == "eraser":
                    self.writer.erase_at(ptr, config.ERASER_RADIUS)
                    erase_active = True
                else:
                    writing = True

            self.writer.update(ptr, writing)
            out = self.writer.render(frame)
            self._palm_erase(hand, g, out)

            if writing:
                pmode = "write"
            elif self.tool == "eraser" and ptr is not None and not in_panel:
                pmode = "erase" if erase_active else "eraser_ready"
        else:
            self.controller.update(hands)
            if self.auto_rotate and self.controller.status == "IDLE":
                self.renderer.rotate(0.012, 0)
            bg = cv2.convertScaleAbs(frame, alpha=0.35) if self.show_camera else None
            out = self.renderer.render(self.model, background=bg)
            self.renderer.draw_info(out, self.model)
            self.tracker.draw(out)
            self.controller.draw_feedback(out)

        if self.save_requested:            # saved before the menu is drawn, so the image is clean
            path = os.path.join(config.OUTPUT_DIR, f"handwall_{int(time.time())}.png")
            cv2.imwrite(path, out)
            self.overlay.toast("Saved")
            print("Saved:", path)
            self.save_requested = False

        self.menu.draw(out)
        self.menu.draw_pointer(out, ptr, pmode)
        if self.mode == config.MODE_3D:
            self.prompt.draw(out, self.prompt_status)
        self.overlay.draw(out, self.mode, self.fps, self._hint(), self._chips())
        if self.gen.busy:
            self._draw_busy(out)
        return out

    def handle_key(self, key):
        if key == 255:
            return

        # While typing in the AI box, every key goes into the text
        if self.mode == config.MODE_3D and self.prompt and self.prompt.focused:
            if self.prompt.key(key) == "submit":
                self._submit_prompt()
            return

        k = chr(key) if 0 < key < 128 else ""

        if key == 27:                         # ESC = leave full screen
            self.fullscreen = False
            self._apply_fullscreen()
            return
        if k == "f":
            self._run({"action": "FULLSCREEN"})
            return

        if k == config.KEY_QUIT:
            self._run({"action": "QUIT"})
        elif k == config.KEY_SWITCH_MODE:
            self._run({"action": "SWITCH_MODE"})
        elif k == config.KEY_SAVE:
            self._run({"action": "SAVE"})
        elif self.mode == config.MODE_WRITE:
            if k == config.KEY_CLEAR:
                self._run({"action": "CLEAR"})
            elif k == config.KEY_UNDO:
                self._run({"action": "UNDO"})
            elif k == "e":
                self._run({"action": "TOOL", "tool": "toggle"})
        else:
            if k == "t":
                self.prompt.focused = True
            elif k == "r":
                self._run({"action": "RESET_VIEW"})
            elif k == "a":
                self._run({"action": "AUTO_ROTATE"})
            elif k == "c":
                self._run({"action": "CAMERA_BG"})
            elif k == "]":
                self.cycle_model(+1)
            elif k == "[":
                self.cycle_model(-1)

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

        prev = time.time()
        frame_count = 0
        while self.running:
            now = time.time()
            self.dt = min(now - prev, 0.1)
            prev = now

            out = self.step()
            if out is None:
                print("No frame from the camera, exiting")
                break

            cv2.imshow(WINDOW, out)

            if frame_count in (0, 3, 10, 30):      # go full screen once the window is visible
                self.fullscreen = True
                self._apply_fullscreen()
            frame_count += 1

            self.handle_key(cv2.waitKey(1) & 0xFF)

            inst = 1.0 / max(self.dt, 1e-6)
            self.fps = 0.9 * self.fps + 0.1 * inst if self.fps else inst

        self.cam.release()
        self.tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    HandWallApp().run()
