"""
main.py — API FastAPI para el Clasificador de Redes Neuronales.

Ejecutar:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /health                    → estado de la API
    GET  /api/status                → estado actual (fase, época, pérdida, etc.)
    POST /api/generate              → generar datos
    POST /api/train                 → iniciar entrenamiento (async)
    POST /api/classify              → clasificar nueva instancia
    GET  /api/plot/error            → PNG evolución error+precisión
    GET  /api/plot/weights          → PNG evolución pesos
    GET  /api/plot/confusion        → PNG matriz de confusión
    GET  /api/data/points           → JSON con todos los puntos generados (sin mallas)
    GET  /api/visualization/3d      → JSON con puntos + mallas de frontera
    GET  /api/results               → métricas y matriz de confusión
    GET  /api/export/csv            → descarga CSV
    GET  /api/export/pdf            → descarga PDF
"""

import threading
import csv
import io
import os
import tempfile
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

from neural_network import NeuralNetwork
from data_generator import DataGenerator
from state import state, Phase
import plots as plt_module
import boundary as bnd_module

# Para el PDF reutilizamos el exporter del proyecto base
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'simulacion_ejemplo_python'))
try:
    from exporter import export_csv as _export_csv_fn, export_pdf as _export_pdf_fn
    HAS_EXPORTER = True
except ImportError:
    HAS_EXPORTER = False


# ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Clasificador Red Neuronal — API",
    description="API para entrenar y usar una red neuronal MLP desde Unity.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════
#  Modelos Pydantic (request/response)
# ═══════════════════════════════════════════════════════════════════════

class GenerateRequest(BaseModel):
    n_classes    : int   = Field(3,   ge=2, le=10)
    equal_instances: bool = True
    n_instances  : int   = Field(100, ge=10, le=5000)
    instances_per_class: Optional[List[int]] = None   # si equal=False
    sep_auto     : bool  = False
    sep_mode     : str   = "global"                   # "global" | "perclass"
    mean_sep     : float = Field(2.5, ge=0.5, le=6.0)
    std_dev      : float = Field(0.6, ge=0.1, le=2.5)
    mean_sep_per_class: Optional[List[float]] = None
    std_dev_per_class : Optional[List[float]] = None
    seed         : int   = 42


class TrainRequest(BaseModel):
    layers_auto  : bool  = True
    hidden_layers: Optional[List[int]] = None          # si auto=False
    act_auto     : bool  = True
    activation   : str   = "relu"                      # relu|sigmoid|tanh
    learning_rate: float = Field(0.01,  ge=1e-5, le=1.0)
    epochs       : int   = Field(1000,  ge=1,    le=50000)
    momentum     : float = Field(0.9,   ge=0.0,  le=0.99)
    record_every : int   = Field(10,    ge=1,    le=1000)


class ClassifyRequest(BaseModel):
    x1: float
    x2: float
    x3: float


# ═══════════════════════════════════════════════════════════════════════
#  Endpoints
# ═══════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    return {"status": "ok", "message": "API LISTA Y CONECTADA"}


@app.post("/api/reset")
def reset_state():
    """Reinicia el estado global: borra datos, modelo y métricas."""
    if state.phase == Phase.TRAINING:
        raise HTTPException(409, "No se puede reiniciar mientras hay un entrenamiento en curso.")
    state.X            = None
    state.y            = None
    state.nn           = None
    state.generator    = None
    state.phase        = Phase.IDLE
    state.epoch        = 0
    state.total_epochs = 0
    state.loss         = 0.0
    state.accuracy     = 0.0
    state.progress     = 0.0
    state.message      = "API lista. Esperando configuracion."
    state.train_config = {}
    state.error_msg    = ""
    return {"ok": True, "message": "Estado reiniciado correctamente."}


@app.get("/api/status")
def get_status():
    return state.to_status_dict()


# ─────────────────────── Generar datos ───────────────────────────────
@app.post("/api/generate")
def generate_data(req: GenerateRequest):
    if state.phase == Phase.TRAINING:
        raise HTTPException(409, "Entrenamiento en curso. Espera a que termine.")

    state.phase   = Phase.GENERATING
    state.message = "GENERANDO DATOS..."

    try:
        n = req.n_classes

        # Instancias
        if req.equal_instances:
            # n_instances = cantidad POR CLASE (el DataGenerator multiplica por n_classes).
            # Con 2 clases y 50 instancias → 50 × 2 = 100 instancias totales.
            instances = req.n_instances
        else:
            if not req.instances_per_class or len(req.instances_per_class) != n:
                raise HTTPException(422, "instances_per_class debe tener n_classes elementos.")
            instances = req.instances_per_class

        # Separabilidad
        if req.sep_auto:
            mean_sep, std_dev = 2.5, 0.6
        elif req.sep_mode == "global":
            mean_sep, std_dev = req.mean_sep, req.std_dev
        else:
            if (not req.mean_sep_per_class or len(req.mean_sep_per_class) != n or
                    not req.std_dev_per_class or len(req.std_dev_per_class) != n):
                raise HTTPException(422, "mean_sep_per_class y std_dev_per_class deben tener n_classes elementos.")
            mean_sep = req.mean_sep_per_class
            std_dev  = req.std_dev_per_class

        gen = DataGenerator(n_classes=n, instances=instances,
                            mean_sep=mean_sep, std_dev=std_dev, seed=req.seed)
        X, y = gen.generate()

        state.generator = gen
        state.X         = X
        state.y         = y
        state.nn        = None
        state.phase     = Phase.IDLE
        score           = gen.separability_score()
        nivel           = "Alta" if score > 3 else "Media" if score > 1.5 else "Baja"
        state.message   = (f"DATOS GENERADOS: {len(y)} instancias | "
                           f"Separabilidad: {score} ({nivel})")

        return {
            "ok"            : True,
            "total"         : int(len(y)),
            "n_classes"     : n,
            "separability"  : score,
            "level"         : nivel,
            "per_class"     : [int(np.sum(y == i)) for i in range(n)],
            "message"       : state.message,
        }

    except HTTPException:
        raise
    except Exception as e:
        state.set_error(str(e))
        raise HTTPException(500, str(e))


# ─────────────────────── Entrenar ────────────────────────────────────
@app.post("/api/train")
def start_training(req: TrainRequest):
    if state.X is None:
        raise HTTPException(400, "Primero genera los datos.")
    if state.phase == Phase.TRAINING:
        raise HTTPException(409, "Ya hay un entrenamiento en curso.")

    try:
        n_classes = len(np.unique(state.y))

        hidden = (NeuralNetwork.suggest_architecture(3, n_classes)
                  if req.layers_auto
                  else req.hidden_layers or [16, 8])

        layer_sizes = [3] + hidden + [n_classes]
        activation  = "relu" if req.act_auto else req.activation

        state.nn          = NeuralNetwork(layer_sizes, activation,
                                          req.learning_rate, req.momentum)
        state.total_epochs = req.epochs
        state.epoch        = 0
        state.loss         = 0.0
        state.accuracy     = 0.0
        state.progress     = 0.0
        state.phase        = Phase.TRAINING
        state.message      = "ENTRENANDO..."
        state.train_config = {
            "n_classes"    : n_classes,
            "instances_str": str([int(np.sum(state.y == i)) for i in range(n_classes)]),
            "mean_sep_str" : str(state.generator.mean_sep),
            "std_dev_str"  : str(state.generator.std_dev),
            "epochs_str"   : str(req.epochs),
        }

        def _worker():
            def cb(epoch, loss, acc, pct):
                state.set_training(epoch, loss, acc, pct)
            try:
                state.nn.train(state.X, state.y,
                               epochs=req.epochs,
                               record_every=req.record_every,
                               callback=cb)
                state.set_done()
            except Exception as ex:
                state.set_error(str(ex))

        threading.Thread(target=_worker, daemon=True).start()

        return {
            "ok"         : True,
            "message"    : "Entrenamiento iniciado.",
            "layer_sizes": layer_sizes,
            "activation" : activation,
        }

    except HTTPException:
        raise
    except Exception as e:
        state.set_error(str(e))
        raise HTTPException(500, str(e))


# ─────────────────────── Clasificar ──────────────────────────────────
@app.post("/api/classify")
def classify(req: ClassifyRequest):
    if state.nn is None or state.phase != Phase.DONE:
        raise HTTPException(400, "Entrena el modelo primero.")

    pt     = np.array([[req.x1, req.x2, req.x3]])
    proba  = state.nn.predict_proba(pt)[0]
    cls_id = int(np.argmax(proba))

    return {
        "class_id"    : cls_id,
        "confidence"  : round(float(proba[cls_id]) * 100, 2),
        "probabilities": [round(float(p) * 100, 2) for p in proba],
    }


# ─────────────────────── Gráficas PNG ────────────────────────────────
def _require_trained():
    if state.nn is None or state.phase != Phase.DONE:
        raise HTTPException(400, "Entrena el modelo primero.")


@app.get("/api/plot/error", response_class=Response)
def plot_error():
    _require_trained()
    return Response(content=plt_module.plot_error(),
                    media_type="image/png")


@app.get("/api/plot/weights", response_class=Response)
def plot_weights():
    _require_trained()
    return Response(content=plt_module.plot_weights(),
                    media_type="image/png")


@app.get("/api/plot/confusion", response_class=Response)
def plot_confusion():
    _require_trained()
    return Response(content=plt_module.plot_confusion_matrix(),
                    media_type="image/png")


# ─────────────────────── Puntos de datos ────────────────────────────
@app.get("/api/data/points")
def get_data_points():
    """Devuelve todos los puntos generados con su clase real (y predicha si hay modelo)."""
    if state.X is None or state.y is None:
        raise HTTPException(400, "Primero genera los datos.")
    has_model = state.nn is not None
    y_pred = state.nn.predict(state.X) if has_model else state.y
    points = [
        {
            "x"           : float(state.X[i, 0]),
            "y"           : float(state.X[i, 1]),
            "z"           : float(state.X[i, 2]),
            "class_id"    : int(state.y[i]),
            "predicted_id": int(y_pred[i]),
            "correct"     : bool(int(state.y[i]) == int(y_pred[i])),
            "confidence"  : 0.0,
        }
        for i in range(len(state.X))
    ]
    return {"points": points, "total": len(points)}


# ─────────────────────── Visualización 3D ────────────────────────────
@app.get("/api/visualization/3d")
def visualization_3d(grid_n: int = 24):
    _require_trained()
    try:
        data = bnd_module.compute_3d_data(grid_n=grid_n)
        return data
    except Exception as e:
        raise HTTPException(500, f"Error generando datos 3D: {e}")


# ─────────────────────── Resultados ──────────────────────────────────
@app.get("/api/results")
def get_results():
    _require_trained()
    nn   = state.nn
    cm_np = nn.confusion_matrix(state.X, state.y)
    acc   = nn.compute_accuracy(state.X, state.y) * 100
    n     = nn.layer_sizes[-1]

    # Unity JsonUtility no puede deserializar int[][] directamente.
    # Cada fila se envuelve en {"data": [...]}, mapeando al wrapper IntArray en C#.
    confusion_matrix_wrapped = [
        {"data": [int(v) for v in row]} for row in cm_np.tolist()
    ]

    per_class = []
    for i in range(n):
        total_real = int(np.sum(state.y == i))
        correct    = int(cm_np[i, i])
        total_pred = int(cm_np[:, i].sum())
        precision  = correct / total_pred * 100 if total_pred > 0 else 0.0
        recall     = correct / total_real * 100 if total_real > 0 else 0.0
        f1         = (2 * precision * recall / (precision + recall)
                      if (precision + recall) > 0 else 0.0)
        per_class.append({
            "class_id"  : i,
            "class_name": f"Clase {i + 1}",
            "total"     : total_real,
            "correct"   : correct,
            "precision" : round(precision, 2),
            "recall"    : round(recall,    2),
            "f1"        : round(f1,        2),
        })

    epochs_done = getattr(nn, 'epochs_done', state.total_epochs)

    return {
        "accuracy"           : round(acc, 2),
        "confusion_matrix"   : confusion_matrix_wrapped,
        "per_class_metrics"  : per_class,
        "architecture"       : nn.layer_sizes,
        "activation"         : nn.activation_name,
        "epochs"             : epochs_done,           # épocas realmente ejecutadas
        "epochs_configured"  : state.total_epochs,    # épocas configuradas por el usuario
        "early_stopped"      : epochs_done < state.total_epochs,
        "total_params"       : sum(w.size for w in nn.W) + sum(b.size for b in nn.b),
    }


# ─────────────────────── Exportar ────────────────────────────────────
@app.get("/api/export/csv")
def export_csv():
    _require_trained()
    if not HAS_EXPORTER:
        raise HTTPException(501, "Módulo exporter no disponible.")

    tmp = os.path.join(tempfile.gettempdir(), "nn_export_data.csv")
    _export_csv_fn(state.X, state.y, state.nn, tmp)
    with open(tmp, 'rb') as f:
        data = f.read()

    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=datos_clasificador.csv"}
    )


@app.get("/api/export/pdf")
def export_pdf():
    _require_trained()
    if not HAS_EXPORTER:
        raise HTTPException(501, "Módulo exporter no disponible.")

    tmp = os.path.join(tempfile.gettempdir(), "nn_export_report.pdf")
    _export_pdf_fn(state.nn, state.generator, state.train_config, tmp)
    with open(tmp, 'rb') as f:
        data = f.read()

    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=reporte_clasificador.pdf"}
    )
