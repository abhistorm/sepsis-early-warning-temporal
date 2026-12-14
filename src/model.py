"""Models from scratch in NumPy: MLP with manual backprop + Adam.

Also a 1-D Platt (logistic) calibrator used to turn the rule-based baseline
score into a probability for calibration comparison.
"""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class Standardizer:
    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class MLPClassifier:
    """Two-hidden-layer MLP, ReLU, dropout-free, Adam, class-weighted BCE."""

    def __init__(self, input_dim: int, hidden: tuple[int, int] = (48, 24),
                 lr: float = 2e-3, weight_decay: float = 1e-4,
                 seed: int = 42):
        rng = np.random.default_rng(seed)
        dims = [input_dim, hidden[0], hidden[1], 1]
        self.W = [rng.normal(0, np.sqrt(2.0 / dims[i]), (dims[i], dims[i + 1]))
                  for i in range(3)]
        self.b = [np.zeros(dims[i + 1]) for i in range(3)]
        self.lr, self.weight_decay = lr, weight_decay
        self._mW = [np.zeros_like(w) for w in self.W]
        self._vW = [np.zeros_like(w) for w in self.W]
        self._mb = [np.zeros_like(b) for b in self.b]
        self._vb = [np.zeros_like(b) for b in self.b]
        self._step = 0
        self.history_: list[dict] = []

    def _forward(self, X: np.ndarray):
        h1 = np.maximum(0.0, X @ self.W[0] + self.b[0])
        h2 = np.maximum(0.0, h1 @ self.W[1] + self.b[1])
        logit = (h2 @ self.W[2] + self.b[2]).ravel()
        return logit, (X, h1, h2)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self._forward(np.asarray(X, dtype=float))[0])

    def _gradients(self, X: np.ndarray, y: np.ndarray, pos_weight: float):
        n = len(y)
        logit, (x, h1, h2) = self._forward(X)
        p = sigmoid(logit)
        w = np.where(y == 1, pos_weight, 1.0)
        loss = -np.sum(w * (y * np.log(p + 1e-12)
                            + (1 - y) * np.log(1 - p + 1e-12))) / np.sum(w)
        dlogit = (w * (p - y) / np.sum(w))[:, None]          # (n,1)
        gW2 = h2.T @ dlogit + self.weight_decay * self.W[2]
        gb2 = dlogit.sum(axis=0)
        dh2 = (dlogit @ self.W[2].T) * (h2 > 0)
        gW1 = h1.T @ dh2 + self.weight_decay * self.W[1]
        gb1 = dh2.sum(axis=0)
        dh1 = (dh2 @ self.W[1].T) * (h1 > 0)
        gW0 = x.T @ dh1 + self.weight_decay * self.W[0]
        gb0 = dh1.sum(axis=0)
        return float(loss), [gW0, gW1, gW2], [gb0, gb1, gb2]

    def _adam_update(self, grads_W, grads_b, beta1=0.9, beta2=0.999, eps=1e-8):
        self._step += 1
        t = self._step
        for params, grads, ms, vs in ((self.W, grads_W, self._mW, self._vW),
                                      (self.b, grads_b, self._mb, self._vb)):
            for i in range(len(params)):
                ms[i] = beta1 * ms[i] + (1 - beta1) * grads[i]
                vs[i] = beta2 * vs[i] + (1 - beta2) * grads[i] ** 2
                m_hat = ms[i] / (1 - beta1 ** t)
                v_hat = vs[i] / (1 - beta2 ** t)
                params[i] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(self, X: np.ndarray, y: np.ndarray, X_val=None, y_val=None,
            epochs: int = 60, batch_size: int = 256, seed: int = 1,
            pos_weight: float | None = None) -> "MLPClassifier":
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=float)
        if pos_weight is None:
            pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
        rng = np.random.default_rng(seed)
        best_val, best_state = np.inf, None
        for epoch in range(epochs):
            perm = rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                idx = perm[start:start + batch_size]
                _, gW, gb = self._gradients(X[idx], y[idx], pos_weight)
                self._adam_update(gW, gb)
            train_loss, _, _ = self._gradients(X, y, pos_weight)
            entry = {"epoch": epoch + 1, "train_loss": train_loss}
            if X_val is not None:
                val_loss, _, _ = self._gradients(
                    np.asarray(X_val, float), np.asarray(y_val, float), 1.0)
                entry["val_loss"] = val_loss
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = ([w.copy() for w in self.W],
                                  [b.copy() for b in self.b])
            self.history_.append(entry)
        if best_state is not None:      # restore best-validation weights
            self.W, self.b = best_state
        return self


class PlattCalibrator:
    """1-D logistic regression on a raw score (Newton iterations)."""

    def __init__(self):
        self.a, self.b = 1.0, 0.0

    def fit(self, scores: np.ndarray, y: np.ndarray,
            iters: int = 50) -> "PlattCalibrator":
        s = np.asarray(scores, dtype=float)
        y = np.asarray(y, dtype=float)
        a, b = 0.5, -2.0
        for _ in range(iters):
            p = sigmoid(a * s + b)
            g = np.array([np.sum((p - y) * s), np.sum(p - y)])
            w = p * (1 - p) + 1e-9
            h = np.array([[np.sum(w * s * s), np.sum(w * s)],
                          [np.sum(w * s), np.sum(w)]])
            step = np.linalg.solve(h + 1e-6 * np.eye(2), g)
            a -= step[0]; b -= step[1]
            if np.max(np.abs(step)) < 1e-10:
                break
        self.a, self.b = float(a), float(b)
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        return sigmoid(self.a * np.asarray(scores, dtype=float) + self.b)
