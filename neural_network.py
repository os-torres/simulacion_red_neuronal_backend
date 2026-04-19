"""
neural_network.py
=================
Implementación de una Red Neuronal Multicapa (MLP) desde cero usando NumPy.

Componentes principales:
  - Inicialización de pesos (Xavier / He)
  - Forward pass con activaciones configurables
  - Backpropagation con gradiente descendiente + momentum
  - Softmax en capa de salida para clasificación multiclase
  - Función de pérdida: entropía cruzada categórica
  - Registro de historial de pérdida, precisión y pesos por época
"""

import numpy as np


class NeuralNetwork:
    """
    Perceptrón multicapa (MLP) para clasificación multiclase.

    Parámetros
    ----------
    layer_sizes : list[int]
        Tamaño de cada capa incluyendo entrada y salida.
        Ejemplo: [3, 8, 4, 3] → entrada 3, dos capas ocultas (8 y 4 neuronas), salida 3 clases.
    activation : str
        Función de activación para capas ocultas: 'sigmoid', 'relu' o 'tanh'.
    learning_rate : float
        Tasa de aprendizaje α.
    momentum : float
        Coeficiente de momentum β (0 = sin momentum).
    seed : int
        Semilla para reproducibilidad.
    """

    ACTIVATIONS = ('sigmoid', 'relu', 'tanh')

    def __init__(self, layer_sizes, activation='relu',
                 learning_rate=0.01, momentum=0.9, seed=42):
        if activation not in self.ACTIVATIONS:
            raise ValueError(f"Activación '{activation}' no válida. Use: {self.ACTIVATIONS}")
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes debe tener al menos entrada y salida.")

        np.random.seed(seed)
        self.layer_sizes    = layer_sizes
        self.activation_name = activation
        self.lr             = learning_rate
        self.momentum_coef  = momentum
        self.n_layers       = len(layer_sizes) - 1   # número de conjuntos W,b

        self._init_weights()
        self._reset_history()

    # ------------------------------------------------------------------ #
    #  Inicialización de pesos                                             #
    # ------------------------------------------------------------------ #
    def _init_weights(self):
        """
        Inicialización de pesos:
        - He   (√2/n_in)      → óptima para ReLU
        - Xavier (√6/(n_in+n_out)) → óptima para sigmoid / tanh
        """
        self.W  = []   # pesos
        self.b  = []   # sesgos (bias)
        self.vW = []   # velocidades momentum para W
        self.vb = []   # velocidades momentum para b

        for i in range(self.n_layers):
            n_in  = self.layer_sizes[i]
            n_out = self.layer_sizes[i + 1]

            if self.activation_name == 'relu':
                scale = np.sqrt(2.0 / n_in)                   # He
            else:
                scale = np.sqrt(6.0 / (n_in + n_out))         # Xavier

            self.W.append(np.random.uniform(-scale, scale, (n_in, n_out)))
            self.b.append(np.zeros((1, n_out)))
            self.vW.append(np.zeros((n_in, n_out)))
            self.vb.append(np.zeros((1, n_out)))

    def _reset_history(self):
        self.loss_history     = []   # pérdida por registro
        self.accuracy_history = []   # precisión por registro
        self.epoch_history    = []   # época real en que se hizo cada registro
        # weight_history[t][l] = array 1D con todos los pesos aplanados de la capa l
        self.weight_history   = []

    # ------------------------------------------------------------------ #
    #  Funciones de activación y sus derivadas                            #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    @staticmethod
    def _relu(z):
        return np.maximum(0.0, z)

    @staticmethod
    def _tanh(z):
        return np.tanh(z)

    @staticmethod
    def _softmax(z):
        """Softmax numéricamente estable."""
        z_s  = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_s)
        return exp_z / (np.sum(exp_z, axis=1, keepdims=True) + 1e-15)

    def _activate(self, z):
        """Aplica la activación configurada."""
        if self.activation_name == 'sigmoid': return self._sigmoid(z)
        if self.activation_name == 'relu':    return self._relu(z)
        if self.activation_name == 'tanh':    return self._tanh(z)

    def _activate_deriv(self, a, z):
        """
        Derivada de la activación.
        - sigmoid: σ'(z) = a(1-a)
        - relu:    1 si z>0, else 0
        - tanh:    1 - a²
        """
        if self.activation_name == 'sigmoid': return a * (1.0 - a)
        if self.activation_name == 'relu':    return (z > 0).astype(float)
        if self.activation_name == 'tanh':    return 1.0 - a ** 2

    # ------------------------------------------------------------------ #
    #  Forward pass                                                        #
    # ------------------------------------------------------------------ #
    def forward(self, X):
        """
        Propagación hacia adelante.
        Guarda activaciones (a) y pre-activaciones (z) para backprop.

        Retorna: y_hat de forma (m, n_clases) con probabilidades softmax.
        """
        self._a = [X]   # activaciones: a[0] = entrada
        self._z = []    # pre-activaciones

        for i in range(self.n_layers):
            z = self._a[-1] @ self.W[i] + self.b[i]
            self._z.append(z)

            if i == self.n_layers - 1:
                a = self._softmax(z)          # capa de salida
            else:
                a = self._activate(z)         # capas ocultas

            self._a.append(a)

        return self._a[-1]   # probabilidades de clase

    # ------------------------------------------------------------------ #
    #  Backpropagation                                                     #
    # ------------------------------------------------------------------ #
    def backward(self, y_one_hot):
        """
        Retropropagación del error.

        La derivada combinada softmax + entropía cruzada es simplemente:
            δ_salida = ŷ - y

        Para capas ocultas:
            δ_i = (δ_{i+1} · Wᵀ_{i+1}) ⊙ f'(z_i)

        Actualización con momentum:
            v = β·v - α·∇W
            W = W + v
        """
        m       = y_one_hot.shape[0]
        deltas  = [None] * self.n_layers

        # Delta capa de salida
        deltas[-1] = self._a[-1] - y_one_hot          # (m, n_out)

        # Deltas capas ocultas (de atrás hacia adelante)
        for i in range(self.n_layers - 2, -1, -1):
            error_back = deltas[i + 1] @ self.W[i + 1].T
            act_d      = self._activate_deriv(self._a[i + 1], self._z[i])
            deltas[i]  = error_back * act_d

        # Actualización de pesos con momentum
        for i in range(self.n_layers):
            dW = (self._a[i].T @ deltas[i]) / m
            db = np.mean(deltas[i], axis=0, keepdims=True)

            self.vW[i] = self.momentum_coef * self.vW[i] - self.lr * dW
            self.vb[i] = self.momentum_coef * self.vb[i] - self.lr * db

            self.W[i] += self.vW[i]
            self.b[i] += self.vb[i]

    # ------------------------------------------------------------------ #
    #  Pérdida y métricas                                                  #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _cross_entropy(y_pred, y_one_hot):
        """Entropía cruzada: L = -Σ y·log(ŷ)"""
        return -float(np.mean(np.sum(y_one_hot * np.log(y_pred + 1e-15), axis=1)))

    def predict(self, X):
        """Clase predicha (índice) para cada instancia."""
        return np.argmax(self.forward(X), axis=1)

    def predict_proba(self, X):
        """Probabilidades de cada clase para cada instancia."""
        return self.forward(X)

    def compute_accuracy(self, X, y):
        """Proporción de instancias clasificadas correctamente."""
        return float(np.mean(self.predict(X) == y))

    def confusion_matrix(self, X, y):
        """Matriz de confusión (n_clases × n_clases)."""
        n   = self.layer_sizes[-1]
        cm  = np.zeros((n, n), dtype=int)
        y_p = self.predict(X)
        for true_c, pred_c in zip(y, y_p):
            cm[true_c][pred_c] += 1
        return cm

    # ------------------------------------------------------------------ #
    #  Entrenamiento                                                       #
    # ------------------------------------------------------------------ #
    def train(self, X, y, epochs=1000, record_every=10, callback=None,
              patience=30, min_delta=1e-3):
        """
        Entrenamiento completo del modelo con early stopping.

        Parámetros
        ----------
        X            : ndarray (m, 3)  — datos de entrada
        y            : ndarray (m,)   — etiquetas de clase (0-indexadas)
        epochs       : int            — número máximo de épocas
        record_every : int            — frecuencia de registro en historial
        callback     : callable(epoch, loss, acc, pct) — para actualizar GUI
        patience     : int            — cantidad de registros consecutivos sin
                                        mejora antes de detener (0 = sin early stopping).
                                        Con record_every=10 y patience=30 → 300 épocas
                                        de paciencia.
        min_delta    : float          — mejora mínima RELATIVA en pérdida para contar
                                        como progreso real y resetear la paciencia.
                                        1e-3 = 0.1% de mejora relativa requerida.

        Retorna
        -------
        (loss_history, accuracy_history, weight_history)
        """
        n_classes = self.layer_sizes[-1]
        y_oh      = self._one_hot(y, n_classes)
        self._reset_history()

        best_loss        = float('inf')
        no_improve_count = 0
        perfect_acc_count = 0   # épocas de registro consecutivas con acc >= 99.9 %
        best_W           = None
        best_b           = None
        self.epochs_done = 0   # épocas realmente ejecutadas

        for epoch in range(1, epochs + 1):
            self.epochs_done = epoch
            y_pred = self.forward(X)
            loss   = self._cross_entropy(y_pred, y_oh)
            self.backward(y_oh)

            registrar = (epoch % record_every == 0
                         or epoch == 1
                         or epoch == epochs)

            if registrar:
                acc = self.compute_accuracy(X, y)
                self.loss_history.append(loss)
                self.accuracy_history.append(acc)
                self.epoch_history.append(epoch)   # época real para eje X de gráficas
                # Snapshot de todos los pesos aplanados por capa
                self.weight_history.append(
                    [self.W[l].flatten().copy() for l in range(self.n_layers)]
                )
                if callback:
                    pct = epoch / epochs
                    callback(epoch, loss, acc, pct)

                # ── Early stopping ────────────────────────────────────────────
                if patience > 0:
                    # Criterio 1: precisión perfecta sostenida (≥ 99.9 % durante
                    # 5 registros consecutivos).  Útil para datasets simples
                    # donde la pérdida sigue bajando mínimamente pero el modelo
                    # ya clasifica perfectamente todos los puntos.
                    if acc >= 0.999:
                        perfect_acc_count += 1
                        if perfect_acc_count >= 5:
                            if best_W is not None:
                                self.W = best_W
                                self.b = best_b
                            break
                    else:
                        perfect_acc_count = 0

                    # Criterio 2: mejora relativa insuficiente en la pérdida.
                    # Se usa mejora relativa en lugar de absoluta para que funcione
                    # tanto con pérdidas grandes (inicio) como pequeñas (convergencia).
                    rel_improve = (best_loss - loss) / (best_loss + 1e-15)
                    if rel_improve > min_delta:
                        # Mejora real → guardar mejores pesos y resetear contador
                        best_loss        = loss
                        no_improve_count = 0
                        best_W = [w.copy() for w in self.W]
                        best_b = [b.copy() for b in self.b]
                    else:
                        no_improve_count += 1
                        if no_improve_count >= patience:
                            # Sin mejora durante `patience` registros → detener
                            # Restaurar los mejores pesos encontrados
                            if best_W is not None:
                                self.W = best_W
                                self.b = best_b
                            break

        return self.loss_history, self.accuracy_history, self.weight_history

    # ------------------------------------------------------------------ #
    #  Utilidades estáticas                                                #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _one_hot(y, n_classes):
        """Convierte vector de etiquetas a codificación one-hot."""
        oh = np.zeros((len(y), n_classes))
        oh[np.arange(len(y)), y.astype(int)] = 1.0
        return oh

    @staticmethod
    def suggest_architecture(n_inputs, n_classes):
        """
        Heurística para sugerir arquitectura automática:
        Dos capas ocultas de tamaño decreciente.
        """
        h1 = max(n_classes * 4, int((n_inputs + n_classes) * 4 / 3))
        h1 = min(h1, 64)
        h2 = max(h1 // 2, n_classes * 2)
        return [h1, h2]

    def get_weight_shapes(self):
        """Retorna lista de strings describiendo dimensiones de cada capa de pesos."""
        shapes = []
        for i in range(self.n_layers):
            n_in  = self.layer_sizes[i]
            n_out = self.layer_sizes[i + 1]
            label = "Salida" if i == self.n_layers - 1 else f"Oculta {i + 1}"
            shapes.append(f"Capa {label}: {n_in}×{n_out} = {n_in * n_out} pesos + {n_out} sesgos")
        return shapes

    def summary(self):
        """Resumen de la arquitectura."""
        lines = ["=" * 50, "  ARQUITECTURA DE LA RED NEURONAL", "=" * 50]
        lines.append(f"  Activación ocultas : {self.activation_name}")
        lines.append(f"  Activación salida  : softmax")
        lines.append(f"  Tasa aprendizaje   : {self.lr}")
        lines.append(f"  Momentum           : {self.momentum_coef}")
        lines.append(f"  Pérdida            : entropía cruzada")
        lines.append("-" * 50)
        total = 0
        for shape in self.get_weight_shapes():
            lines.append(f"  {shape}")
            # extract numbers for count
        for i in range(self.n_layers):
            total += self.W[i].size + self.b[i].size
        lines.append(f"  Total parámetros   : {total}")
        lines.append("=" * 50)
        return "\n".join(lines)
