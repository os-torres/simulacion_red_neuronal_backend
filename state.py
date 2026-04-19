"""
state.py — Estado global compartido de la aplicación FastAPI.
Un solo objeto AppState es importado por todos los módulos.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import numpy as np
from neural_network import NeuralNetwork
from data_generator import DataGenerator


class Phase(str, Enum):
    IDLE       = "idle"
    GENERATING = "generating"
    TRAINING   = "training"
    DONE       = "done"
    ERROR      = "error"


@dataclass
class AppState:
    # ── Fase y mensajes ───────────────────────────────────────────────
    phase   : Phase  = Phase.IDLE
    message : str    = "API lista. Esperando configuración."

    # ── Progreso de entrenamiento ─────────────────────────────────────
    epoch        : int   = 0
    total_epochs : int   = 0
    loss         : float = 0.0
    accuracy     : float = 0.0
    progress     : float = 0.0   # 0.0 – 1.0

    # ── Datos y modelo ────────────────────────────────────────────────
    generator : Optional[DataGenerator] = None
    nn        : Optional[NeuralNetwork]  = None
    X         : Optional[np.ndarray]    = None
    y         : Optional[np.ndarray]    = None

    # ── Config guardada para el PDF ───────────────────────────────────
    train_config : dict = field(default_factory=dict)

    # ── Error ─────────────────────────────────────────────────────────
    error_msg : str = ""

    def set_training(self, epoch: int, loss: float, acc: float, pct: float):
        self.phase    = Phase.TRAINING
        self.epoch    = epoch
        self.loss     = loss
        self.accuracy = acc
        self.progress = pct
        self.message  = (
            f"ENTRENANDO... ÉPOCA {epoch}/{self.total_epochs} | "
            f"PÉRDIDA: {loss:.4f} | PRECISIÓN: {acc*100:.1f}%"
        )

    def set_done(self):
        self.phase    = Phase.DONE
        self.progress = 1.0
        acc           = self.nn.compute_accuracy(self.X, self.y) if self.nn is not None else 0
        self.accuracy = acc
        # Épocas realmente ejecutadas (puede ser < total_epochs por early stopping)
        done = getattr(self.nn, 'epochs_done', self.total_epochs)
        self.epoch = done   # sincronizar con el último epoch real
        early = done < self.total_epochs
        if early:
            epoch_str = f"{done}/{self.total_epochs} (parada temprana (!)"
        else:
            epoch_str = f"{done}/{self.total_epochs}"
        self.message = (
            f"ENTRENAMIENTO FINALIZADO | "
            f"PRECISIÓN: {acc*100:.2f}% | "
            f"ÉPOCAS: {epoch_str}"
        )
        # Guardar para el PDF
        self.train_config['epochs_done_str'] = str(done)
        self.train_config['early_stopped']   = early

    def set_error(self, msg: str):
        self.phase     = Phase.ERROR
        self.error_msg = msg
        self.message   = f"ERROR: {msg}"

    def to_status_dict(self) -> dict:
        return {
            "phase"        : self.phase,
            "message"      : self.message,
            "epoch"        : self.epoch,
            "total_epochs" : self.total_epochs,
            "loss"         : round(self.loss, 6),
            "accuracy"     : round(self.accuracy, 6),
            "accuracy_pct" : round(self.accuracy * 100, 2),
            "progress"     : round(self.progress, 4),
            "has_data"     : self.X is not None,
            "has_model"    : self.nn is not None and self.phase == Phase.DONE,
        }


# Instancia única global
state = AppState()
