"""
boundary.py — Cálculo de mallas 3D de fronteras de decisión.

Usa marching cubes (scikit-image) sobre el campo de probabilidad P(clase_i)
para extraer la isosuperficie donde P = 0.5, que corresponde exactamente
a la frontera de decisión de la red neuronal para cada clase.
"""

import numpy as np
from skimage.measure import marching_cubes
from state import state

# Colores HEX por clase (orden: Clase 1 = verde, Clase 2 = azul, Clase 3 = rojo, …)
# class_id 0 → Clase 1, class_id 1 → Clase 2, etc.
CLASS_COLORS = [
    "#2ECC71",  # verde    — Clase 1 (id 0)
    "#3498DB",  # azul     — Clase 2 (id 1)
    "#E74C3C",  # rojo     — Clase 3 (id 2)
    "#F39C12",  # naranja  — Clase 4 (id 3)
    "#9B59B6",  # morado   — Clase 5 (id 4)
    "#1ABC9C",  # turquesa — Clase 6 (id 5)
    "#E67E22",  # ámbar    — Clase 7 (id 6)
    "#34495E",  # pizarra  — Clase 8 (id 7)
    "#FF6B6B",  # rosa     — Clase 9 (id 8)
    "#4ECDC4",  # aqua     — Clase 10 (id 9)
]


def compute_3d_data(grid_n: int = 24, margin: float = 1.1) -> dict:
    """
    Calcula todos los datos necesarios para la visualización 3D en Unity:
      - bounds: caja delimitadora del espacio de datos
      - points: todos los puntos de entrenamiento con clase real y predicha
      - boundaries: mallas de fronteras de decisión (una por clase)
      - centers: centros de cada clase (estrella en Unity)
      - colors: colores HEX por clase
      - accuracy: precisión global

    Parámetros
    ----------
    grid_n : resolución de la grilla 3D (grid_n³ puntos)
    margin : margen extra alrededor del bounding box de los datos
    """
    nn  = state.nn
    X   = state.X
    y   = state.y
    gen = state.generator

    y_pred  = nn.predict(X)
    n_cls   = nn.layer_sizes[-1]
    proba   = nn.predict_proba(X)

    # ── Bounding box ────────────────────────────────────────────────
    x_min, x_max = float(X[:, 0].min()) - margin, float(X[:, 0].max()) + margin
    y_min, y_max = float(X[:, 1].min()) - margin, float(X[:, 1].max()) + margin
    z_min, z_max = float(X[:, 2].min()) - margin, float(X[:, 2].max()) + margin

    bounds = {
        "x_min": x_min, "x_max": x_max,
        "y_min": y_min, "y_max": y_max,
        "z_min": z_min, "z_max": z_max,
    }

    # ── Puntos de entrenamiento ─────────────────────────────────────
    points = []
    for i in range(len(X)):
        points.append({
            "x"             : float(X[i, 0]),
            "y"             : float(X[i, 1]),
            "z"             : float(X[i, 2]),
            "class_id"      : int(y[i]),
            "predicted_id"  : int(y_pred[i]),
            "correct"       : bool(y[i] == y_pred[i]),
            "confidence"    : float(proba[i, int(y_pred[i])]),
        })

    # ── Centros de clase ────────────────────────────────────────────
    centers = []
    if gen and gen.centers:
        for i, c in enumerate(gen.centers):
            centers.append({
                "class_id": i,
                "x": float(c[0]),
                "y": float(c[1]),
                "z": float(c[2]),
            })

    # ── Fronteras de decisión (marching cubes) ──────────────────────
    xr = np.linspace(x_min, x_max, grid_n)
    yr = np.linspace(y_min, y_max, grid_n)
    zr = np.linspace(z_min, z_max, grid_n)
    Xg, Yg, Zg = np.meshgrid(xr, yr, zr, indexing='ij')
    grid_pts   = np.c_[Xg.ravel(), Yg.ravel(), Zg.ravel()]

    proba_grid = nn.predict_proba(grid_pts)   # (N³, n_cls)

    sx = (x_max - x_min) / (grid_n - 1)
    sy = (y_max - y_min) / (grid_n - 1)
    sz = (z_max - z_min) / (grid_n - 1)

    boundaries = []
    for cls_i in range(n_cls):
        p_field = proba_grid[:, cls_i].reshape(grid_n, grid_n, grid_n)

        # Verificar que el campo cruza 0.5 (si no, no hay isosuperficie)
        if p_field.min() >= 0.5 or p_field.max() <= 0.5:
            continue

        try:
            verts, faces, _, _ = marching_cubes(
                p_field, level=0.5, spacing=(sx, sy, sz)
            )
            # Trasladar al espacio de datos real
            verts += np.array([x_min, y_min, z_min], dtype=np.float32)

            # Limitar cantidad de vértices para rendimiento en Unity
            MAX_VERTS = 8000
            if len(verts) > MAX_VERTS:
                # Submuestreo uniforme de caras
                ratio   = MAX_VERTS / len(verts)
                mask    = np.random.default_rng(0).random(len(faces)) < ratio
                faces   = faces[mask]
                # Reindexar vértices usados
                used    = np.unique(faces)
                remap   = {old: new for new, old in enumerate(used)}
                verts   = verts[used]
                faces   = np.array([[remap[v] for v in tri] for tri in faces])

            # Unity JsonUtility no puede deserializar float[][] directamente.
            # Enviamos cada vértice/triángulo como {"data": [...]},
            # que mapea exactamente a los wrappers FloatArray3 / IntArray3 en C#.
            vertices_raw  = [{"data": [float(v[0]), float(v[1]), float(v[2])]}
                              for v in verts]
            triangles_raw = [{"data": [int(f[0]), int(f[1]), int(f[2])]}
                              for f in faces]

            boundaries.append({
                "class_id"     : cls_i,
                "color"        : CLASS_COLORS[cls_i % len(CLASS_COLORS)],
                "vertices_raw" : vertices_raw,
                "triangles_raw": triangles_raw,
            })
        except (ValueError, RuntimeError):
            # marching_cubes falla si no hay superficie válida
            continue

    return {
        "bounds"     : bounds,
        "points"     : points,
        "centers"    : centers,
        "boundaries" : boundaries,
        "colors"     : CLASS_COLORS[:n_cls],
        "n_classes"  : n_cls,
        "accuracy"   : round(nn.compute_accuracy(X, y) * 100, 2),
        "total_points": len(points),
    }
