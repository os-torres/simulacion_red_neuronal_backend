"""
plots.py — Generación de gráficas PNG en memoria para la API.
"""

import io
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from state import state


def _fig_to_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ────────────────────────────────────────────────────────────────────
#  Gráfica: Evolución del error y precisión
# ────────────────────────────────────────────────────────────────────
def plot_error() -> bytes:
    nn = state.nn
    # epoch_history contiene la época real de cada registro (eje X correcto).
    # Fallback a índices si el atributo no existe (compatibilidad hacia atrás).
    t = getattr(nn, 'epoch_history', None) or list(range(len(nn.loss_history)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), facecolor='#F0F4F8')

    ax1.plot(t, nn.loss_history, color='#E74C3C', linewidth=2)
    ax1.fill_between(t, nn.loss_history, alpha=0.15, color='#E74C3C')
    ax1.set_title('Pérdida (Entropía Cruzada)', fontweight='bold', fontsize=11)
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Pérdida')
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor('#FAFBFC')

    acc_pct = [a * 100 for a in nn.accuracy_history]
    ax2.plot(t, acc_pct, color='#3498DB', linewidth=2)
    ax2.fill_between(t, acc_pct, alpha=0.15, color='#3498DB')
    ax2.set_title('Precisión por época', fontweight='bold', fontsize=11)
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Precisión (%)')
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3)
    ax2.set_facecolor('#FAFBFC')

    final_acc = nn.accuracy_history[-1] * 100 if nn.accuracy_history else 0
    epochs_done = getattr(nn, 'epochs_done', t[-1] if t else 0)
    fig.suptitle(
        f'Evolución del Entrenamiento  |  Épocas: {epochs_done}  |  Precisión final: {final_acc:.2f}%',
        fontsize=12, fontweight='bold', y=1.02
    )
    fig.tight_layout()
    return _fig_to_bytes(fig)


# ────────────────────────────────────────────────────────────────────
#  Gráfica: Evolución de pesos
# ────────────────────────────────────────────────────────────────────
def plot_weights() -> bytes:
    nn       = state.nn
    n_layers = nn.n_layers
    t        = getattr(nn, 'epoch_history', None) or list(range(len(nn.weight_history)))

    fig, axes = plt.subplots(n_layers, 1,
                             figsize=(11, max(3.5 * n_layers, 7)),
                             facecolor='#F0F4F8')
    if n_layers == 1:
        axes = [axes]

    for li in range(n_layers):
        ax    = axes[li]
        n_in  = nn.layer_sizes[li]
        n_out = nn.layer_sizes[li + 1]
        total = n_in * n_out
        label = 'Salida' if li == n_layers - 1 else f'Oculta {li + 1}'

        w_ser = np.array([nn.weight_history[s][li] for s in range(len(t))])
        MAX   = 80
        if total > MAX:
            idx   = np.random.default_rng(0).choice(total, MAX, replace=False)
            w_ser = w_ser[:, idx]
            nota  = f' (muestra {MAX}/{total})'
        else:
            nota = ''

        cmap = plt.cm.get_cmap('tab20', w_ser.shape[1])
        for k in range(w_ser.shape[1]):
            ax.plot(t, w_ser[:, k], alpha=0.5, linewidth=0.8, color=cmap(k % 20))

        ax.set_title(f'Capa {label}  ({n_in}×{n_out} = {total} pesos{nota})',
                     fontsize=9, fontweight='bold')
        ax.set_xlabel('Época', fontsize=8)
        ax.set_ylabel('Valor del peso', fontsize=8)
        ax.grid(True, alpha=0.2)
        ax.set_facecolor('#FAFBFC')
        ax.tick_params(labelsize=7)

    fig.suptitle('Evolución de Todos los Pesos por Capa',
                 fontsize=12, fontweight='bold', y=1.01)
    fig.tight_layout()
    return _fig_to_bytes(fig)


# ────────────────────────────────────────────────────────────────────
#  Gráfica: Matriz de confusión
# ────────────────────────────────────────────────────────────────────
def plot_confusion_matrix() -> bytes:
    nn = state.nn
    cm = nn.confusion_matrix(state.X, state.y)
    n  = cm.shape[0]

    sz = max(3.5, n * 1.1)
    fig, ax = plt.subplots(figsize=(sz, sz * 0.85), facecolor='#F0F4F8')

    im = ax.imshow(cm, cmap='Blues', aspect='auto')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f'Clase {i + 1}' for i in range(n)], rotation=30, ha='right')
    ax.set_yticklabels([f'Clase {i + 1}' for i in range(n)])
    ax.set_xlabel('Predicho', fontsize=9)
    ax.set_ylabel('Real', fontsize=9)

    thr = cm.max() / 2.0
    for r in range(n):
        for c in range(n):
            ax.text(c, r, str(cm[r, c]), ha='center', va='center', fontsize=11,
                    color='white' if cm[r, c] > thr else 'black', fontweight='bold')

    acc = nn.compute_accuracy(state.X, state.y) * 100
    ax.set_title(f'Matriz de Confusión  |  Precisión global: {acc:.2f}%',
                 fontsize=11, fontweight='bold', pad=12)
    fig.tight_layout()
    return _fig_to_bytes(fig)
