# ai/model_generator.py - builds 3D models from a text name using Gemini / Mistral / OpenRouter / OpenAI

import os
import re
import json
import math
import time
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import trimesh
from dotenv import load_dotenv

import config
from modules.viewer3d.model_loader import LoadedModel

load_dotenv()

# All of these speak the OpenAI-style chat/completions format
PROVIDERS = {
    "gemini": dict(
        url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        model_envs=("GEMINI_MODEL",),
        default_model="gemini-flash-latest",
    ),
    "mistral": dict(
        url="https://api.mistral.ai/v1/chat/completions",
        key_envs=("MISTRAL_API_KEY",),
        model_envs=("MISTRAL_MODEL",),
        default_model="mistral-large-latest",
    ),
    "openrouter": dict(
        url="https://openrouter.ai/api/v1/chat/completions",
        key_envs=("OPENROUTER_API_KEY",),
        model_envs=("OPENROUTER_MODEL", "MODEL"),
        default_model="openai/gpt-4o",
    ),
    "openai": dict(
        url="https://api.openai.com/v1/chat/completions",
        key_envs=("OPENAI_API_KEY",),
        model_envs=("OPENAI_MODEL",),
        default_model="gpt-4o",
    ),
}
ORDER = ("gemini", "mistral", "openrouter", "openai")

SHAPES = ("box", "sphere", "ellipsoid", "cylinder", "cone", "capsule", "torus")
_UP = trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])   # Z axis -> Y axis

SYSTEM_PROMPT = """You are an expert 3D modeler. Convert the requested object into a 3D model built ONLY from simple primitives.

Reply with ONLY one JSON object, no other text, in this exact shape:
{"plan": "one short sentence: list the main real-world parts of the object and where each one goes", "name": "...", "parts": [ {"shape": "...", "size": [x, y, z], "pos": [x, y, z], "rot": [rx, ry, rz], "color": "#RRGGBB"} ]}

Coordinate system: Y is up, X is right, the object's FRONT faces +Z. Keep the whole object inside roughly a 2 x 2 x 2 box centered at the origin. The lowest point of the object should be near y = -1.

Shapes and what "size" means (always full dimensions, not radii):
- box: [width x, height y, depth z]
- sphere / ellipsoid: [diameter x, diameter y, diameter z]
- cylinder: its axis runs along Y, [diameter, height, diameter]
- cone: axis along Y, apex pointing up, [base diameter, height, base diameter]
- capsule: axis along Y, [diameter, total height, diameter]
- torus: a ring lying flat in the XZ plane, [outer diameter, tube thickness, outer diameter]

"pos" is the CENTER of the part. "rot" is in degrees about the part's own center (X first, then Y, then Z).

Rotation tips (very important):
- To lay a cylinder/capsule along the X axis use rot [0,0,90]. To lay it along the Z axis use rot [90,0,0].
- To stand a torus up as a wheel whose ring is in the YZ plane (for something that moves along Z), use rot [0,0,90]. For a ring in the XY plane use rot [90,0,0].
- To tilt a bar (like a bike frame tube or a roof), combine a rotation with the right pos so its two ends touch the parts it connects.

Rules:
- Build EXACTLY the object requested. Think about its real structure first (what the real object is made of), then model each real part. Never build a different object.
- Use between 12 and 45 parts. More parts means more recognizable detail.
- Every part must touch or overlap the neighbouring parts so the object is connected.
- Use realistic proportions and realistic colors, different colors for different materials.
- Never output anything except the JSON.
"""

REVIEW_PROMPT = """You are a strict 3D model reviewer. You receive an object name and a JSON 3D model built from primitives (same format as below). Fix its problems and return the COMPLETE corrected JSON, nothing else.

Format: {"plan": "...", "name": "...", "parts": [ {"shape": "box|sphere|ellipsoid|cylinder|cone|capsule|torus", "size": [x, y, z], "pos": [x, y, z], "rot": [rx, ry, rz], "color": "#RRGGBB"} ]}
Coordinates: Y up, X right, front faces +Z, whole object inside about a 2x2x2 box, lowest point near y = -1. "size" = full dimensions, "pos" = part center, "rot" in degrees. Cylinder/cone/capsule axis is Y; to lay one along X use rot [0,0,90], along Z use rot [90,0,0]. A torus is flat in XZ; rot [0,0,90] stands it up as a wheel in the YZ plane.

Check and fix:
1. Is it really the requested object? If not, rebuild it correctly.
2. Add missing real-world parts that make it recognizable.
3. Every part must touch or overlap its neighbours. Move floating parts so they connect.
4. Fix wrong rotations, wrong sizes and unrealistic proportions or colors.
Keep between 12 and 45 parts. Output ONLY the JSON.
"""


# ---------------- Helpers ----------------
def slugify(name):
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s[:40] or "model"


def _cache_path(name):
    return os.path.join(config.GENERATED_DIR, slugify(name) + ".json")


def _load_cache(name):
    p = _cache_path(name)
    if os.path.isfile(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def _save_cache(name, spec):
    os.makedirs(config.GENERATED_DIR, exist_ok=True)
    with open(_cache_path(name), "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=1)


def _parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b == -1:
        raise ValueError("The AI did not return JSON (try a bigger model)")
    return json.loads(text[a:b + 1])


def _api_error(r):
    try:
        data = r.json()
        if isinstance(data, list):
            data = data[0]
        err = data.get("error", data)
        msg = err.get("message", "") if isinstance(err, dict) else str(err)
    except Exception:
        msg = r.text[:120]
    hints = {
        400: "Bad request or key (check the key and model name)",
        401: "Invalid API key (check your .env)",
        402: "Out of credit or no billing set up on this account",
        403: "This key is not allowed to use this model",
        404: "Unknown model name (check the model in your .env)",
        429: "Rate limit or quota reached. Wait a bit and try again",
    }
    head = hints.get(r.status_code, f"API error {r.status_code}")
    return f"{head}: {msg}"[:220]


# ---------------- Providers ----------------
def _first_env(names):
    for n in names:
        v = os.getenv(n, "").strip()
        if v:
            return v
    return ""


def available_providers():
    """Providers whose key is in .env: [(name, url, key, model)]. AI_PROVIDER goes first."""
    wanted = os.getenv("AI_PROVIDER", "").strip().lower()
    order = ([wanted] if wanted in PROVIDERS else []) + [p for p in ORDER if p != wanted]
    found = []
    for name in order:
        cfg = PROVIDERS[name]
        key = _first_env(cfg["key_envs"])
        if key:
            model = _first_env(cfg["model_envs"]) or cfg["default_model"]
            found.append((name, cfg["url"], key, model))
    if not found:
        raise RuntimeError("No API key found. Add GEMINI_API_KEY (or another key) to your .env")
    return found


def _call(provider, system, user):
    """Send one request to one provider and return the reply as a JSON dict."""
    name, url, key, model = provider
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if name == "openrouter":
        headers["HTTP-Referer"] = "http://localhost"
        headers["X-Title"] = "HandWall"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response_format": {"type": "json_object"},
    }
    if name == "openrouter":
        payload["max_tokens"] = 3500      # keeps the request inside small credit balances

    def post(body):
        last = None
        for _ in range(2):
            try:
                return requests.post(url, headers=headers, json=body,
                                     timeout=config.AI_TIMEOUT)
            except requests.exceptions.Timeout:
                raise RuntimeError(f"{name} did not answer within {config.AI_TIMEOUT}s")
            except requests.exceptions.RequestException as e:
                last = e                      # connection dropped: try once more
                time.sleep(1.5)
        raise RuntimeError(f"{name} network error: {str(last)[:90]}")

    r = post(payload)

    # Some models do not support JSON mode: retry without it
    if r.status_code in (400, 404, 422) and "response_format" in payload:
        payload.pop("response_format")
        r = post(payload)

    if r.status_code != 200:
        raise RuntimeError(_api_error(r))

    data = r.json()
    if isinstance(data, list):
        data = data[0]
    if "choices" not in data:
        err = data.get("error", {})
        msg = err.get("message", str(data)) if isinstance(err, dict) else str(err)
        raise RuntimeError(f"AI error: {msg[:150]}")

    content = data["choices"][0]["message"].get("content") or ""
    if isinstance(content, list):
        content = "".join(c.get("text", "") for c in content if isinstance(c, dict))
    if not content.strip():
        raise RuntimeError("The AI returned an empty reply")
    return _parse_json(content)


def ask_single(name, provider):
    """Single mode: one provider builds the model."""
    print(f"[AI] {provider[0]} | model: {provider[3]}")
    spec = _call(provider, SYSTEM_PROMPT, f'Build a 3D model of: "{name}"')
    if spec.get("plan"):
        print("[AI] plan:", str(spec["plan"])[:200])
    return spec


# ---------------- Mesh building ----------------
def _vec(v, default, n=3):
    try:
        out = [float(x) for x in v]
        if len(out) == n:
            return out
        if len(out) == 1:
            return out * n
    except Exception:
        pass
    return list(default)


def _hex(c):
    c = str(c).strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    try:
        return [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    except Exception:
        return [190, 190, 200]


def _primitive(shape, size, subdiv, sections):
    sx, sy, sz = size
    if shape == "box":
        m = trimesh.creation.box(extents=[1, 1, 1])
    elif shape in ("sphere", "ellipsoid"):
        m = trimesh.creation.icosphere(subdivisions=subdiv, radius=0.5)
    elif shape == "cylinder":
        m = trimesh.creation.cylinder(radius=0.5, height=1.0, sections=sections)
        m.apply_transform(_UP)
    elif shape == "cone":
        m = trimesh.creation.cone(radius=0.5, height=1.0, sections=sections)
        m.apply_transform(_UP)
    elif shape == "capsule":
        d = max(min(sx, sz), 1e-3)
        cyl_h = max(sy / d - 1.0, 0.05)
        m = trimesh.creation.capsule(height=cyl_h, radius=0.5, count=[6, sections])
        m.apply_transform(_UP)
    elif shape == "torus":
        r = max(sy / 2.0, 1e-3)
        R = sx / 2.0 - r
        if R <= r * 0.5:
            R = r * 1.5
        m = trimesh.creation.torus(major_radius=R, minor_radius=r,
                                   major_sections=sections,
                                   minor_sections=max(8, sections // 2))
        m.apply_transform(_UP)
    else:
        raise ValueError(f"Unknown shape: {shape}")

    # Center the shape and scale its bounding box to the exact size
    m.apply_translation(-m.bounds.mean(axis=0))
    ext = np.maximum(m.extents, 1e-9)
    scale = np.array([sx, sy, sz]) / ext
    m.apply_transform(np.diag([scale[0], scale[1], scale[2], 1.0]))
    return m


def build_model(name, spec):
    parts = spec.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("The AI returned no parts")
    parts = parts[:config.MAX_PARTS]

    detailed = len(parts) <= 14
    subdiv = 2 if detailed else 1
    sections = 24 if detailed else 16

    verts, faces, cols = [], [], []
    offset = 0
    for p in parts:
        try:
            shape = str(p.get("shape", "box")).lower()
            if shape not in SHAPES:
                shape = "box"
            size = [min(max(abs(s), 0.005), 6.0) for s in _vec(p.get("size"), (0.3, 0.3, 0.3))]
            pos = _vec(p.get("pos"), (0, 0, 0))
            rot = _vec(p.get("rot"), (0, 0, 0))
            color = _hex(p.get("color", "#BBBBBB"))

            m = _primitive(shape, size, subdiv, sections)
            R = trimesh.transformations.euler_matrix(
                math.radians(rot[0]), math.radians(rot[1]), math.radians(rot[2]), "sxyz")
            m.apply_transform(R)
            m.apply_translation(pos)

            verts.append(np.asarray(m.vertices, dtype=np.float32))
            faces.append(np.asarray(m.faces, dtype=np.int64) + offset)
            cols.append(np.tile(np.array(color, dtype=np.uint8), (len(m.faces), 1)))
            offset += len(m.vertices)
        except Exception as e:
            print("[AI] skipped one part:", e)

    if not verts:
        raise ValueError("No part could be built")

    V = np.vstack(verts)
    F = np.vstack(faces).astype(np.int32)
    C = np.vstack(cols).astype(np.uint8)

    mn, mx = V.min(axis=0), V.max(axis=0)
    center = (mn + mx) / 2.0
    radius = float(np.linalg.norm(mx - mn) / 2.0) or 1.0
    V = ((V - center) / radius).astype(np.float32)

    model = LoadedModel(name, V, F, C)
    model.cull = True
    return model


# ---------------- Score (which model is better) ----------------
def score_spec(spec):
    """0..1: connected parts, number of parts, color variety and bounds."""
    parts = spec.get("parts") if isinstance(spec, dict) else None
    if not isinstance(parts, list) or not parts:
        return 0.0

    boxes, colors = [], set()
    for p in parts[:config.MAX_PARTS]:
        try:
            size = np.array([min(max(abs(s), 0.005), 6.0)
                             for s in _vec(p.get("size"), (0.3, 0.3, 0.3))])
            pos = np.array(_vec(p.get("pos"), (0, 0, 0)))
            rot = _vec(p.get("rot"), (0, 0, 0))
            R = trimesh.transformations.euler_matrix(
                math.radians(rot[0]), math.radians(rot[1]), math.radians(rot[2]), "sxyz")[:3, :3]
            half = np.abs(R) @ (size / 2.0)
            boxes.append((pos - half, pos + half))
            colors.add(str(p.get("color", "")).lower())
        except Exception:
            continue

    n = len(boxes)
    if n == 0:
        return 0.0

    # Union-find: which parts touch each other
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tol = 0.04
    for i in range(n):
        for j in range(i + 1, n):
            a0, a1 = boxes[i]
            b0, b1 = boxes[j]
            if np.all(a0 <= b1 + tol) and np.all(b0 <= a1 + tol):
                parent[find(i)] = find(j)

    sizes = {}
    for i in range(n):
        r = find(i)
        sizes[r] = sizes.get(r, 0) + 1
    connected = max(sizes.values()) / n

    all_min = np.min([b[0] for b in boxes], axis=0)
    all_max = np.max([b[1] for b in boxes], axis=0)
    in_bounds = 1.0 if float(np.max(all_max - all_min)) <= 4.5 else 0.5

    score = (0.45 * connected
             + 0.25 * min(n, 30) / 30.0
             + 0.15 * min(len(colors), 6) / 6.0
             + 0.15 * in_bounds)
    if n < 8:
        score *= 0.6
    return score


# ---------------- Team mode ----------------
def _team_spec(name, providers, status):
    """All providers build in parallel, the best wins, then another one reviews it."""
    status(f"{len(providers)} AI models are thinking")

    def gen(p):
        t0 = time.time()
        try:
            spec = _call(p, SYSTEM_PROMPT, f'Build a 3D model of: "{name}"')
            sc = score_spec(spec)
            print(f"[Team] {p[0]} ({p[3]}): score {sc:.2f}, {len(spec.get('parts', []))} parts, "
                  f"{time.time() - t0:.0f}s")
            if spec.get("plan"):
                print(f"[Team]   plan: {str(spec['plan'])[:140]}")
            return p, spec, sc, None
        except Exception as e:
            print(f"[Team] {p[0]} failed: {e}")
            return p, None, 0.0, str(e)

    with ThreadPoolExecutor(max_workers=len(providers)) as ex:
        results = list(ex.map(gen, providers))

    good = [r for r in results if r[1] is not None and r[2] > 0]
    if not good:
        errs = "; ".join(f"{r[0][0]}: {r[3]}" for r in results if r[3])
        raise RuntimeError(f"No model returned a usable answer. {errs}"[:220])

    good.sort(key=lambda r: r[2], reverse=True)
    best_p, best_spec, best_score, _ = good[0]
    print(f"[Team] winner: {best_p[0]} (score {best_score:.2f})")

    # Review with a different provider that actually worked (if there is one)
    others = [r[0] for r in good if r[0][0] != best_p[0]]
    reviewer = others[0] if others else best_p
    status(f"{reviewer[0]} is reviewing")
    try:
        t0 = time.time()
        user = f'Object requested: "{name}"\nModel JSON:\n{json.dumps(best_spec)}'
        fixed = _call(reviewer, REVIEW_PROMPT, user)
        fixed_score = score_spec(fixed)
        print(f"[Team] review by {reviewer[0]}: score {fixed_score:.2f} "
              f"(was {best_score:.2f}), {time.time() - t0:.0f}s")
        if fixed_score >= best_score:
            print("[Team] using the reviewed version")
            return fixed
        print("[Team] review did not improve it, keeping the original")
    except Exception as e:
        print("[Team] review failed:", e)
    return best_spec


# ---------------- Background generator ----------------
class ModelGenerator:
    """Runs in a background thread so the screen never freezes."""

    def __init__(self):
        self.busy = False
        self.name = ""
        self.status = ""
        self._started = 0.0
        self._results = queue.Queue()

    @property
    def elapsed(self):
        return time.time() - self._started if self.busy else 0.0

    def _set_status(self, text):
        self.status = text

    def request(self, name):
        if self.busy:
            return False
        self.busy = True
        self.name = name
        self.status = ""
        self._started = time.time()
        threading.Thread(target=self._work, args=(name,), daemon=True).start()
        return True

    def _work(self, name):
        try:
            spec = _load_cache(name)
            from_api = spec is None
            if from_api:
                providers = available_providers()
                mode = os.getenv("AI_MODE", "single").strip().lower()
                if mode == "team" and len(providers) >= 2:
                    spec = _team_spec(name, providers, self._set_status)
                else:
                    self._set_status("AI is thinking")
                    spec = ask_single(name, providers[0])
            model = build_model(name, spec)
            if from_api:
                _save_cache(name, spec)      # only a model that built correctly is cached
            self._results.put((name, model, None))
        except Exception as e:
            self._results.put((name, None, str(e)))

    def poll(self):
        """Returns (name, model, error) when a job has finished, otherwise None."""
        try:
            item = self._results.get_nowait()
        except queue.Empty:
            return None
        self.busy = False
        return item
