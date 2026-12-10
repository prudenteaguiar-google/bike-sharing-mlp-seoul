"""
MLP network with one hidden layer, sigmoid and backpropagation with momentum.

Copied UNCHANGED from the author's earlier course project
(projeto_rede_neural/rede_neural.py: sigmoid function and MLP class), so that
this work uses exactly the same network as the earlier studies. Only the parts
specific to that dataset were removed (WDBC loading, classification metrics
and main). This English version is a translation of names and comments only;
the computation is identical.
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + e^-z), with clipping to avoid overflow in exp()."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


class MLP:
    """Multilayer perceptron with one hidden layer and sigmoid activation."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int):
        rng = np.random.default_rng(seed)

        # Xavier/Glorot initialization: limit = sqrt(6 / (n_in + n_out)).
        # Keeps the signal variance between layers and prevents the sigmoid
        # from saturating (derivative ~ 0) already in the first epoch.
        lim1 = np.sqrt(6.0 / (n_in + n_hidden))
        lim2 = np.sqrt(6.0 / (n_hidden + n_out))

        self.W1 = rng.uniform(-lim1, lim1, size=(n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.uniform(-lim2, lim2, size=(n_hidden, n_out))
        self.b2 = np.zeros(n_out)

        # accumulators of the momentum term
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)

        self.rng = rng

    # ---------------------------------------------------------------- forward
    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (hidden activation, output activation)."""
        a1 = sigmoid(X @ self.W1 + self.b1)
        a2 = sigmoid(a1 @ self.W2 + self.b2)
        return a1, a2

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Class predicted by the WTA criterion (index of the winning neuron)."""
        return np.argmax(self.forward(X)[1], axis=1)

    # --------------------------------------------------------------- backward
    def backpropagate(self, X: np.ndarray, Y: np.ndarray,
                      rate: float, momentum: float) -> None:
        """One weight update by backpropagation over the batch (X, Y)."""
        n = X.shape[0]
        a1, a2 = self.forward(X)

        # Output layer: error x sigmoid derivative  ->  d = (a - y) * a(1-a)
        delta2 = (a2 - Y) * a2 * (1.0 - a2)
        grad_W2 = a1.T @ delta2 / n
        grad_b2 = delta2.mean(axis=0)

        # Hidden layer: backpropagated error x sigmoid derivative
        delta1 = (delta2 @ self.W2.T) * a1 * (1.0 - a1)
        grad_W1 = X.T @ delta1 / n
        grad_b1 = delta1.mean(axis=0)

        # Update with momentum:  v = momentum*v - rate*grad ;  w = w + v
        self.vW2 = momentum * self.vW2 - rate * grad_W2
        self.vb2 = momentum * self.vb2 - rate * grad_b2
        self.vW1 = momentum * self.vW1 - rate * grad_W1
        self.vb1 = momentum * self.vb1 - rate * grad_b1

        self.W2 += self.vW2
        self.b2 += self.vb2
        self.W1 += self.vW1
        self.b1 += self.vb1

    # ----------------------------------------------------------------- error
    def squared_error(self, X: np.ndarray, Y: np.ndarray) -> float:
        """Mean squared error per pattern: (1/2) * sum of the squared errors."""
        _, a2 = self.forward(X)
        return float(0.5 * np.sum((Y - a2) ** 2, axis=1).mean())

    # ----------------------------------------------------------------- train
    def train(self, X: np.ndarray, Y: np.ndarray, epochs: int, rate: float,
              momentum: float, batch: int, min_error: float,
              ) -> tuple[list[float], bool]:
        """Trains the network.

        Returns (error curve, stopped_early). Training is interrupted
        when the training error becomes <= min_error (stopping criterion).
        """
        n = X.shape[0]
        batch_size = min(batch, n)
        curve: list[float] = []

        for _ in range(epochs):
            # Shuffle at every epoch so that the order of the patterns does
            # not introduce bias in the updates.
            order = self.rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                self.backpropagate(X[idx], Y[idx], rate, momentum)

            error = self.squared_error(X, Y)
            curve.append(error)

            if error <= min_error:
                return curve, True

        return curve, False



# ============================================================================
# VARIANT FOR REGRESSION -- added in this work (exp02)
# ============================================================================
class MLPLinearOutput(MLP):
    """MLP with a sigmoid hidden layer and a LINEAR (identity) output neuron.

    Why it exists
    -------------
    With a sigmoid output the network only produces values in (0, 1). With the
    target scaled by the training min-max to [0.1 ; 0.9], this creates a CEILING:
    in the Xin protocol (training only on 2011, maximum of 651 rentals) the
    network cannot predict above 732, and 2012 reaches 977. With the linear
    output there is no ceiling: the network can extrapolate above (or below)
    what it saw in training.

    What changes with respect to the original MLP (and only this)
    --------------------------------------------------------------
    forward:        a2 = a1 @ W2 + b2               (no sigmoid at the output)
    backpropagate:  delta2 = (a2 - y)               (without the derivative a2(1 - a2))
    Initialization, hidden layer, momentum, batches and stopping criterion are
    the same, inherited from the MLP class.
    """

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a1 = sigmoid(X @ self.W1 + self.b1)
        a2 = a1 @ self.W2 + self.b2
        return a1, a2

    def backpropagate(self, X: np.ndarray, Y: np.ndarray,
                      rate: float, momentum: float) -> None:
        n = X.shape[0]
        a1, a2 = self.forward(X)

        # Linear output: the derivative of the identity is 1, the delta is just the error
        delta2 = a2 - Y
        grad_W2 = a1.T @ delta2 / n
        grad_b2 = delta2.mean(axis=0)

        delta1 = (delta2 @ self.W2.T) * a1 * (1.0 - a1)
        grad_W1 = X.T @ delta1 / n
        grad_b1 = delta1.mean(axis=0)

        self.vW2 = momentum * self.vW2 - rate * grad_W2
        self.vb2 = momentum * self.vb2 - rate * grad_b2
        self.vW1 = momentum * self.vW1 - rate * grad_W1
        self.vb1 = momentum * self.vb1 - rate * grad_b1

        self.W2 += self.vW2
        self.b2 += self.vb2
        self.W1 += self.vW1
        self.b1 += self.vb1


def build(output_activation: str, n_in: int, n_hidden: int, n_out: int, seed: int,
          n_hidden2: int = 0) -> MLP:
    """Original MLP (sigmoid output), the linear-output variant or the two-hidden-layer one."""
    if n_hidden2 > 0:
        if output_activation != "sigmoid":
            raise ValueError("two-hidden-layer MLP implemented only with sigmoid output")
        return MLP2(n_in, n_hidden, n_hidden2, n_out, seed)
    return (MLPLinearOutput if output_activation == "linear" else MLP)(n_in, n_hidden, n_out, seed)


# ============================================================================
# DEEP MLP -- added in this work (exp13)
# ============================================================================
class MLP2(MLP):
    """MLP with TWO sigmoid hidden layers: inputs -> n_hidden -> n_hidden2 -> output.

    Same recipe as the original MLP, extended by one layer: Xavier
    initialization in each layer, sigmoid in all of them, backpropagation with
    momentum and the same mini-batches, shuffling and stopping criterion (train
    and squared_error are inherited without change).

    The delta of each layer is the delta of the layer above backpropagated
    through the weights, times the sigmoid derivative a(1 - a):
        delta3 = (a3 - y) a3 (1 - a3)
        delta2 = (delta3 W3^T) a2 (1 - a2)
        delta1 = (delta2 W2^T) a1 (1 - a1)
    """

    WEIGHTS = ("W1", "b1", "W2", "b2", "W3", "b3")

    def __init__(self, n_in: int, n_hidden: int, n_hidden2: int, n_out: int, seed: int):
        super().__init__(n_in, n_hidden, n_hidden2, seed)   # W1 (in x hidden) and W2 (hidden x hidden2)
        lim3 = np.sqrt(6.0 / (n_hidden2 + n_out))
        self.W3 = self.rng.uniform(-lim3, lim3, size=(n_hidden2, n_out))
        self.b3 = np.zeros(n_out)
        self.vW3 = np.zeros_like(self.W3)
        self.vb3 = np.zeros_like(self.b3)

    def forward(self, X: np.ndarray) -> tuple[tuple, np.ndarray]:
        """Returns ((hidden activation 1, hidden activation 2), output activation)."""
        a1 = sigmoid(X @ self.W1 + self.b1)
        a2 = sigmoid(a1 @ self.W2 + self.b2)
        a3 = sigmoid(a2 @ self.W3 + self.b3)
        return (a1, a2), a3

    def backpropagate(self, X: np.ndarray, Y: np.ndarray,
                      rate: float, momentum: float) -> None:
        n = X.shape[0]
        (a1, a2), a3 = self.forward(X)

        delta3 = (a3 - Y) * a3 * (1.0 - a3)
        delta2 = (delta3 @ self.W3.T) * a2 * (1.0 - a2)
        delta1 = (delta2 @ self.W2.T) * a1 * (1.0 - a1)

        for W, b, vW, vb, delta, a_prev in (("W3", "b3", "vW3", "vb3", delta3, a2),
                                            ("W2", "b2", "vW2", "vb2", delta2, a1),
                                            ("W1", "b1", "vW1", "vb1", delta1, X)):
            setattr(self, vW, momentum * getattr(self, vW) - rate * (a_prev.T @ delta / n))
            setattr(self, vb, momentum * getattr(self, vb) - rate * delta.mean(axis=0))
            setattr(self, W, getattr(self, W) + getattr(self, vW))
            setattr(self, b, getattr(self, b) + getattr(self, vb))


# ============================================================================
# EARLY STOPPING -- added in this work (exp11)
# ============================================================================
def train_with_stopping(network: MLP, X: np.ndarray, Y: np.ndarray,
                        X_mon: np.ndarray, Y_mon: np.ndarray, max_epochs: int,
                        rate: float, momentum: float, batch: int, patience: int,
                        ) -> tuple[list[float], list[float], int, bool]:
    """Trains until the error on a MONITOR set stops falling; keeps the best epoch.

    At every epoch (the same as in MLP.train: shuffle, mini-batches, momentum)
    the error on the monitor is measured -- hours that the network does not use
    to adjust weights. If it does not improve for `patience` consecutive epochs,
    training stops and the weights go back to those of the best epoch
    (Goodfellow, Bengio and Courville, Deep Learning, alg. 7.1).

    Returns (training curve, monitor curve, best epoch, stopped before the maximum).
    """
    curve: list[float] = []
    curve_mon: list[float] = []
    best, best_epoch = np.inf, 0
    weights = None
    names = getattr(network, "WEIGHTS", ("W1", "b1", "W2", "b2"))
    for epoch in range(1, max_epochs + 1):
        c, _ = network.train(X, Y, 1, rate, momentum, batch, 0.0)
        curve += c
        e_mon = network.squared_error(X_mon, Y_mon)
        curve_mon.append(e_mon)
        if e_mon < best:
            best, best_epoch = e_mon, epoch
            weights = {p: getattr(network, p).copy() for p in names}
        elif epoch - best_epoch >= patience:
            break
    for p, v in weights.items():
        setattr(network, p, v)
    return curve, curve_mon, best_epoch, len(curve) < max_epochs
