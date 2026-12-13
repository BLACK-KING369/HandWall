# modules/viewer3d/model_loader.py - load and normalize 3D models (trimesh, no native DLLs)

import os
import numpy as np
import trimesh
import config

SUPPORTED = (".obj", ".stl", ".ply", ".off", ".glb", ".gltf")
MAX_FACES = 30000   # models with more triangles are simplified if possible


class LoadedModel:
    """
    vertices : (N, 3) float32, centered and scaled into a unit sphere
    faces    : (M, 3) int
    colors   : (M, 3) uint8 RGB, one color per triangle
    cull     : True for closed shapes (hides back faces when viewed from outside)
    """

    def __init__(self, name, vertices, faces, colors):
        self.name = name
        self.vertices = vertices
        self.faces = faces
        self.colors = colors
        self.radius = 1.0
        self.cull = False

    @property
    def vertex_count(self):
        return len(self.vertices)

    @property
    def triangle_count(self):
        return len(self.faces)


def list_models():
    """Supported model files inside assets/models."""
    if not os.path.isdir(config.MODELS_DIR):
        return []
    return sorted(f for f in os.listdir(config.MODELS_DIR)
                  if f.lower().endswith(SUPPORTED))


def _resolve(path_or_name):
    """Accepts a full path, a file name, or a name without extension."""
    if os.path.isfile(path_or_name):
        return path_or_name
    candidate = os.path.join(config.MODELS_DIR, path_or_name)
    if os.path.isfile(candidate):
        return candidate
    key = os.path.splitext(path_or_name)[0].lower()
    for f in list_models():
        if os.path.splitext(f)[0].lower() == key:
            return os.path.join(config.MODELS_DIR, f)
    for f in list_models():
        if key in f.lower():
            return os.path.join(config.MODELS_DIR, f)
    raise FileNotFoundError(f"Model not found: {path_or_name}")


def _to_single_mesh(obj):
    """Turn a Scene or a Trimesh into one Trimesh."""
    if isinstance(obj, trimesh.Scene):
        meshes = [g for g in obj.dump() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError("No mesh found in the file")
        return trimesh.util.concatenate(meshes)
    return obj


def _face_colors(mesh):
    """RGB color per triangle. Falls back to a light grey-blue."""
    default = np.array([200, 205, 225], dtype=np.uint8)
    try:
        fc = np.asarray(mesh.visual.face_colors)[:, :3]
        if len(fc) == len(mesh.faces):
            # If every face has the same default grey, use the nicer default instead
            if len(np.unique(fc, axis=0)) > 1:
                return fc.astype(np.uint8)
    except Exception:
        pass
    return np.tile(default, (len(mesh.faces), 1))


def _finalize(name, mesh):
    """Normalize the mesh and wrap it in a LoadedModel."""
    if len(mesh.faces) > MAX_FACES:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=MAX_FACES)
            print(f"[Loader] Model simplified -> {len(mesh.faces)} triangles")
        except Exception:
            print(f"[Loader] Warning: {len(mesh.faces)} triangles, FPS may drop. "
                  "Use a smaller model or run `pip install fast-simplification`.")

    v = np.asarray(mesh.vertices, dtype=np.float32)
    mn, mx = v.min(axis=0), v.max(axis=0)
    center = (mn + mx) / 2.0
    radius = float(np.linalg.norm(mx - mn) / 2.0) or 1.0
    v = (v - center) / radius

    return LoadedModel(name, v, np.asarray(mesh.faces, dtype=np.int32), _face_colors(mesh))


def load_model(path_or_name):
    path = _resolve(path_or_name)
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported format: {ext}. Supported: {SUPPORTED}")

    obj = trimesh.load(path)
    mesh = _to_single_mesh(obj)
    if len(mesh.faces) == 0:
        raise ValueError("The file is empty or corrupted")
    return _finalize(os.path.basename(path), mesh)


def sample_model():
    """
    Built-in test model (no file needed): a blue torus with an orange ball
    inside its tube, handy for testing the zoom-inside view.
    """
    torus = trimesh.creation.torus(major_radius=1.0, minor_radius=0.35,
                                   major_sections=60, minor_sections=30)
    torus.visual.face_colors = [60, 170, 255, 255]

    ball = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
    ball.apply_translation([1.0, 0.0, 0.0])
    ball.visual.face_colors = [255, 130, 30, 255]

    m = _finalize("sample_torus", trimesh.util.concatenate([torus, ball]))
    m.cull = True
    return m
