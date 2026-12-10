"""
Copied UNCHANGED from the author's earlier course project
(projeto_rede_neural/elman.py, the Elman network used on the Petrobras series),
so that this work uses the same implementation. This English version is a
translation of names and comments only; the computation is identical.
"""

"""
Elman network -- simple recurrent network (Simple Recurrent Network).

Difference with respect to the MLP
----------------------------------
The MLP has no memory: each sample is processed independently. In the
TDNN the memory was put at the INPUT, presenting the last D days at once.
The Elman network puts the memory INSIDE the network: the hidden layer of the
previous step is copied to a context layer and fed back as an additional input.

    h(t) = sigmoid( x(t) . W1  +  h(t-1) . Wc  +  b1 )
    y(t) = sigmoid( h(t) . W2  +  b2 )

The context layer always has the same size as the hidden layer -- it is a
copy of it. The copy is made with fixed weight 1, with no parameters to train;
what is trained is Wc, the matrix that takes the context back to the hidden layer.

Practical consequences
----------------------
1. THE ORDER OF THE SAMPLES MATTERS. Shuffling would destroy the chain
   h(t-1) -> h(t) that constitutes the memory. That is why this training goes
   through the sequence in chronological order, unlike MLP.train, which
   shuffles at every epoch.

2. THERE IS NO MINI-BATCH. The context has to flow from one sample to the
   next, so the update is made at every time step. Equivalent to batch = 1.

3. THE GRADIENT IS TRUNCATED AT ONE STEP. The context enters the computation
   as if it were a fixed external input: the error is not propagated back in
   time. This is the original formulation of Elman (1990), simpler and more
   stable than full BPTT, and sufficient for short dependencies.

The context is reset to zero at the start of each epoch and at the start of
each evaluated sequence: without this the state of one sequence would leak into
the next.
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    """1 / (1 + e^-z), with clipping to avoid overflow in exp()."""
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


class Elman:
    """Elman network with one recurrent hidden layer and sigmoid output."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int):
        rng = np.random.default_rng(seed)

        # Xavier/Glorot on each matrix, considering its own fan-in/fan-out.
        # Wc connects the hidden layer to itself, so it uses n_hidden on both sides.
        lim1 = np.sqrt(6.0 / (n_in + n_hidden))
        limc = np.sqrt(6.0 / (n_hidden + n_hidden))
        lim2 = np.sqrt(6.0 / (n_hidden + n_out))

        self.W1 = rng.uniform(-lim1, lim1, size=(n_in, n_hidden))
        self.Wc = rng.uniform(-limc, limc, size=(n_hidden, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.uniform(-lim2, lim2, size=(n_hidden, n_out))
        self.b2 = np.zeros(n_out)

        # accumulators of the momentum term
        self.vW1 = np.zeros_like(self.W1)
        self.vWc = np.zeros_like(self.Wc)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)

        self.n_in, self.n_hidden, self.n_out = n_in, n_hidden, n_out
        self.rng = rng

    # ------------------------------------------------------------------
    def initial_context(self) -> np.ndarray:
        """Zeroed state -- 'the network has not seen anything yet'."""
        return np.zeros(self.n_hidden)

    def step(self, x: np.ndarray, context: np.ndarray
             ) -> tuple[np.ndarray, np.ndarray]:
        """One time step. Returns (hidden activation, output)."""
        h = sigmoid(x @ self.W1 + context @ self.Wc + self.b1)
        y = sigmoid(h @ self.W2 + self.b2)
        return h, y

    def forward(self, X: np.ndarray, context: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
        """Goes through the whole sequence without training.

        Returns (outputs, final context). The final context allows continuing
        the sequence in another call -- used to warm up the memory with the
        training data before evaluating the following test block.
        """
        ctx = self.initial_context() if context is None else context.copy()
        Y = np.zeros((X.shape[0], self.n_out))
        for t in range(X.shape[0]):
            h, y = self.step(X[t], ctx)
            Y[t] = y
            ctx = h
        return Y, ctx

    def squared_error(self, X: np.ndarray, Y: np.ndarray,
                      context: np.ndarray | None = None) -> float:
        """Mean squared error per pattern: (1/2) * sum of the squared errors."""
        pred, _ = self.forward(X, context)
        return float(0.5 * np.sum((Y - pred) ** 2, axis=1).mean())

    # ------------------------------------------------------------------
    def train(self, X: np.ndarray, Y: np.ndarray, epochs: int, rate: float,
              momentum: float, batch: int, min_error: float
              ) -> tuple[list[float], bool]:
        """Trains by going through the sequence in chronological order.

        The signature repeats that of MLP.train so that the same experiment
        code serves both networks. The `batch` parameter is ACCEPTED AND
        IGNORED: the context forces an update at every time step.

        Returns (error curve per epoch, stopped_early).
        """
        n = X.shape[0]
        curve: list[float] = []

        for _ in range(epochs):
            ctx = self.initial_context()   # the epoch starts without memory
            total = 0.0

            for t in range(n):
                # --- forward ---
                h = sigmoid(X[t] @ self.W1 + ctx @ self.Wc + self.b1)
                y = sigmoid(h @ self.W2 + self.b2)

                error = y - Y[t]
                total += 0.5 * float(error @ error)

                # --- backward (truncated: the context enters as a fixed input) ---
                d2 = error * y * (1.0 - y)
                d1 = (self.W2 @ d2) * h * (1.0 - h)

                # --- update with momentum ---
                self.vW2 = momentum * self.vW2 - rate * np.outer(h, d2)
                self.vb2 = momentum * self.vb2 - rate * d2
                self.vW1 = momentum * self.vW1 - rate * np.outer(X[t], d1)
                self.vWc = momentum * self.vWc - rate * np.outer(ctx, d1)
                self.vb1 = momentum * self.vb1 - rate * d1

                self.W2 += self.vW2
                self.b2 += self.vb2
                self.W1 += self.vW1
                self.Wc += self.vWc
                self.b1 += self.vb1

                # the context of the next step is the hidden activation of this
                # one, computed with the weights from before the update
                ctx = h

            epoch_error = total / n
            curve.append(epoch_error)
            if epoch_error <= min_error:
                return curve, True

        return curve, False
