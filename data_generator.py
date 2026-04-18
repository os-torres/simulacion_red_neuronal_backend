"""
data_generator.py
=================
Generación automática y aleatoria de datos para clasificación multiclase en 3D.

Cada clase se representa como una nube de puntos gaussiana (cluster) en el espacio
tridimensional (x1, x2, x3). Los parámetros de separabilidad permiten controlar:
  - Media    : distancia entre los centros de las clases (qué tan separadas están).
  - Desv. estándar : dispersión de cada nube (qué tan compacta o difusa es cada clase).

Ambos parámetros pueden definirse de forma global (igual para todas las clases)
o de forma individual por clase.
"""

import numpy as np


class DataGenerator:
    """
    Generador de datos sintéticos 3D para clasificación multiclase.

    Parámetros
    ----------
    n_classes : int
        Número de clases (≥ 2).
    instances : int | list[int]
        Número de instancias. Si es int, todas las clases tendrán la misma cantidad.
        Si es lista, debe tener longitud n_classes.
    mean_sep : float | list[float]
        Separación media (distancia desde el origen a cada centro de clase).
        Si es float, aplica a todas las clases. Si es lista, una por clase.
    std_dev : float | list[float]
        Desviación estándar (dispersión) de cada nube.
        Si es float, aplica a todas las clases. Si es lista, una por clase.
    seed : int
        Semilla aleatoria para reproducibilidad.
    """

    def __init__(self, n_classes=3, instances=100,
                 mean_sep=2.5, std_dev=0.6, seed=None):
        self.n_classes = n_classes
        self.seed      = seed

        # Normalizar instances a lista
        if isinstance(instances, (int, float)):
            self.instances = [int(instances)] * n_classes
        else:
            if len(instances) != n_classes:
                raise ValueError("La longitud de 'instances' debe coincidir con n_classes.")
            self.instances = [int(v) for v in instances]

        # Normalizar mean_sep a lista
        if isinstance(mean_sep, (int, float)):
            self.mean_sep = [float(mean_sep)] * n_classes
        else:
            if len(mean_sep) != n_classes:
                raise ValueError("La longitud de 'mean_sep' debe coincidir con n_classes.")
            self.mean_sep = [float(v) for v in mean_sep]

        # Normalizar std_dev a lista
        if isinstance(std_dev, (int, float)):
            self.std_dev = [float(std_dev)] * n_classes
        else:
            if len(std_dev) != n_classes:
                raise ValueError("La longitud de 'std_dev' debe coincidir con n_classes.")
            self.std_dev = [float(v) for v in std_dev]

        self.X       = None
        self.y       = None
        self.centers = None   # centros de cada clase (útil para visualización)

    # ------------------------------------------------------------------ #
    #  Generación de centros de clase                                      #
    # ------------------------------------------------------------------ #
    def _compute_centers(self):
        """
        Coloca los centros de las clases distribuidos uniformemente
        en una esfera 3D usando el método de Fibonacci.
        La escala de cada centro se ajusta por su mean_sep individual.
        """
        n = self.n_classes

        if n == 1:
            return [np.zeros(3)]

        # Distribución uniforme en la esfera unitaria (puntos de Fibonacci)
        golden_ratio = (1 + np.sqrt(5)) / 2
        unit_dirs = []
        for i in range(n):
            theta = np.arccos(1 - 2 * (i + 0.5) / n)
            phi   = 2 * np.pi * i / golden_ratio
            unit_dirs.append(np.array([
                np.sin(theta) * np.cos(phi),
                np.sin(theta) * np.sin(phi),
                np.cos(theta)
            ]))

        # Escalar cada dirección por su propia separación media
        centers = [unit_dirs[i] * self.mean_sep[i] for i in range(n)]
        return centers

    # ------------------------------------------------------------------ #
    #  Generación de datos                                                 #
    # ------------------------------------------------------------------ #
    def generate(self):
        """
        Genera el dataset.

        Retorna
        -------
        X : ndarray (m_total, 3) — coordenadas x1, x2, x3
        y : ndarray (m_total,)  — etiquetas de clase (0-indexadas)
        """
        if self.seed is not None:
            np.random.seed(self.seed)

        self.centers = self._compute_centers()
        X_parts = []
        y_parts = []

        for cls_idx in range(self.n_classes):
            n    = self.instances[cls_idx]
            mu   = self.centers[cls_idx]
            sigma = self.std_dev[cls_idx]

            # Puntos gaussianos alrededor del centro
            points = np.random.randn(n, 3) * sigma + mu
            X_parts.append(points)
            y_parts.append(np.full(n, cls_idx, dtype=int))

        self.X = np.vstack(X_parts)
        self.y = np.concatenate(y_parts)

        # Mezclar aleatoriamente
        idx = np.random.permutation(len(self.y))
        self.X = self.X[idx]
        self.y = self.y[idx]

        return self.X, self.y

    # ------------------------------------------------------------------ #
    #  Información del dataset                                             #
    # ------------------------------------------------------------------ #
    def summary(self):
        """Resumen del dataset generado."""
        if self.X is None:
            return "Datos no generados aún."
        lines = ["=" * 50, "  DATASET GENERADO", "=" * 50]
        lines.append(f"  Total instancias : {len(self.y)}")
        lines.append(f"  Clases           : {self.n_classes}")
        lines.append("-" * 50)
        for i in range(self.n_classes):
            n_i = int(np.sum(self.y == i))
            c   = self.centers[i] if self.centers else [0, 0, 0]
            lines.append(
                f"  Clase {i}  →  {n_i} instancias | "
                f"centro=({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) | "
                f"σ={self.std_dev[i]:.2f}"
            )
        lines.append("=" * 50)
        return "\n".join(lines)

    def separability_score(self):
        """
        Índice simple de separabilidad:
        Razón entre la distancia mínima entre centros y la desviación estándar máxima.
        Valores > 3 indican buena separabilidad.
        """
        if self.centers is None or self.n_classes < 2:
            return None
        min_dist = float('inf')
        for i in range(self.n_classes):
            for j in range(i + 1, self.n_classes):
                d = np.linalg.norm(np.array(self.centers[i]) - np.array(self.centers[j]))
                min_dist = min(min_dist, d)
        max_std = max(self.std_dev)
        return round(min_dist / (max_std + 1e-8), 3)
