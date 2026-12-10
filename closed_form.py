"""
Networks trained in closed form, without backpropagation -- added in this
work (exp14) as a comparison with the MLP.

Both have a FIXED hidden layer (not trained by gradient) and a LINEAR output
whose weights come from a single regularized least-squares computation
(ridge regression):

    beta = (A^T A + lambda I)^-1 A^T Y,   A = [H | 1]   (H = hidden activations)

That is why there are no epochs, rate, momentum or batch: training is the
solution of a linear system and takes fractions of a second. 'lambda'
(parameter ridge) prevents A^T A from being ill-conditioned when there are many
hidden neurons.

ELM (Extreme Learning Machine; Huang, Zhu and Siew, 2006)
    sigmoid hidden layer with RANDOM weights and biases (uniform in [-1, 1]),
    drawn once and never adjusted. Only the output is trained.

RBF (Radial Basis Function; Broomhead and Lowe, 1988; Haykin, ch. 5)
    hidden layer of Gaussians  phi_j(x) = exp(-||x - c_j||^2 / (2 sigma^2)).
    Centers c_j: k-means (k-means++ initialization) over the training inputs.
    Width of each center: RMS distance to the 2 nearest centers
    (P-nearest neighbours of Moody and Darken, 1989). Only the output is trained.
    Haykin's common width, sigma = d_max / sqrt(2k), was tried first and
    failed: in 53 dimensions with 200 centers it is too narrow, almost all the
    Gaussians give ~0 and the network predicts a constant (R2 ~ 0).

Interface identical to the MLP's (train, forward, squared_error), so that they
enter the same walk-forward of 03_train_network.py without change.
"""

import numpy as np

from mlp import sigmoid


class _ClosedFormLinearOutput:
    """Linear output fitted by regularized least squares (common to ELM and RBF)."""

    def __init__(self, ridge: float, seed: int):
        self.lam = ridge
        self.rng = np.random.default_rng(seed)
        self.beta = None

    def hidden_activations(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        H = self.hidden_activations(X)
        return H, H @ self.beta[:-1] + self.beta[-1]

    def squared_error(self, X: np.ndarray, Y: np.ndarray) -> float:
        _, s = self.forward(X)
        return float(0.5 * np.sum((Y - s) ** 2, axis=1).mean())

    def _fit_output(self, X: np.ndarray, Y: np.ndarray) -> None:
        H = self.hidden_activations(X)
        A = np.hstack([H, np.ones((len(H), 1))])
        self.beta = np.linalg.solve(A.T @ A + self.lam * np.eye(A.shape[1]), A.T @ Y)

    def train(self, X, Y, epochs=None, rate=None, momentum=None, batch=None,
              min_error=None) -> tuple[list[float], bool]:
        """Same signature as the MLP's; epochs, rate, momentum and batch are ignored."""
        self._prepare(X)
        self._fit_output(X, Y)
        return [self.squared_error(X, Y)], False

    def _prepare(self, X: np.ndarray) -> None:
        pass


class ELM(_ClosedFormLinearOutput):
    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int,
                 ridge: float):
        super().__init__(ridge, seed)
        self.W = self.rng.uniform(-1.0, 1.0, size=(n_in, n_hidden))
        self.b = self.rng.uniform(-1.0, 1.0, size=n_hidden)

    def hidden_activations(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(X @ self.W + self.b)


def _dist2(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between the rows of X and of C."""
    d = (X ** 2).sum(1)[:, None] - 2.0 * X @ C.T + (C ** 2).sum(1)[None, :]
    return np.maximum(d, 0.0)


class RBF(_ClosedFormLinearOutput):
    def __init__(self, n_in: int, n_hidden: int, n_out: int, seed: int,
                 ridge: float, kmeans_iterations: int = 50):
        super().__init__(ridge, seed)
        self.k, self.iter = n_hidden, kmeans_iterations
        self.C, self.sigma = None, None

    def _prepare(self, X: np.ndarray) -> None:
        """Centers by k-means (k-means++) and Haykin width."""
        n = len(X)
        C = [X[self.rng.integers(n)]]
        d = _dist2(X, np.array(C))[:, 0]
        for _ in range(1, self.k):              # k-means++: far from the centers already chosen
            C.append(X[self.rng.choice(n, p=d / d.sum())])
            d = np.minimum(d, _dist2(X, C[-1][None, :])[:, 0])
        C = np.array(C)
        for _ in range(self.iter):              # Lloyd
            cluster = _dist2(X, C).argmin(1)
            new = C.copy()
            for j in range(self.k):
                members = X[cluster == j]
                if len(members):
                    new[j] = members.mean(0)
            if np.allclose(new, C):
                break
            C = new
        self.C = C
        # width of each center: RMS distance to the P = 2 nearest centers
        dc = _dist2(C, C)
        np.fill_diagonal(dc, np.inf)
        self.sigma = np.sqrt(np.sort(dc, axis=1)[:, :2].mean(axis=1))

    def hidden_activations(self, X: np.ndarray) -> np.ndarray:
        return np.exp(-_dist2(X, self.C) / (2.0 * self.sigma[None, :] ** 2))
