"""A small multilayer perceptron with hand-written backpropagation, and Adam."""

from __future__ import annotations

import numpy as np


class MLP:
    """Fully connected network: tanh hidden layers, linear output."""

    def __init__(self, sizes: list[int], rng: np.random.Generator, dtype=np.float32) -> None:
        self.sizes = list(sizes)
        self.weights = []
        self.biases = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            scale = np.sqrt(2.0 / (n_in + n_out))  # Glorot
            self.weights.append((scale * rng.standard_normal((n_in, n_out))).astype(dtype))
            self.biases.append(np.zeros(n_out, dtype=dtype))

    @property
    def params(self) -> list[np.ndarray]:
        return self.weights + self.biases

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Output and the activations of every layer (input first), for ``backward``."""
        activations = [x]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = x @ w + b
            if i < len(self.weights) - 1:
                x = np.tanh(x)
                activations.append(x)
        return x, activations

    def backward(self, activations, grad_out) -> tuple[list[np.ndarray], np.ndarray]:
        """Gradients of the loss for ``params`` and for the input, given dL/d(output)."""
        n = len(self.weights)
        grad_w, grad_b = [None] * n, [None] * n
        grad = grad_out
        for i in reversed(range(n)):
            grad_w[i] = activations[i].T @ grad
            grad_b[i] = grad.sum(axis=0)
            grad = grad @ self.weights[i].T
            if i > 0:
                grad = grad * (1.0 - activations[i] ** 2)
        return grad_w + grad_b, grad


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8) -> None:
        self.params, self.lr, self.beta1, self.beta2, self.eps = params, lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads) -> None:
        self.t += 1
        lr = self.lr * np.sqrt(1 - self.beta2**self.t) / (1 - self.beta1**self.t)
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m += (1 - self.beta1) * (g - m)
            v += (1 - self.beta2) * (g * g - v)
            p -= (lr * m / (np.sqrt(v) + self.eps)).astype(p.dtype)
