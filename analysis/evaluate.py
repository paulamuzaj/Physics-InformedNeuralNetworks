"""Compare trained models with the exact solution of the Burgers equation."""
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.pinn import NU

COLORS = {
    "PINN": "#4a6cf0",
    "small PINN": "#7cc4f0",
    "QAPINN": "#e0cf9a",
    "QAPINN no CNOT": "#f884aa",  
}


def exact_solution(x, t):
    """Exact u(x, t) for a vector x and one time t (Cole-Hopf formula)."""
    if t == 0:
        return -np.sin(np.pi * x)
    # the formula contains integrals, computed here as weighted sums
    nodes, weights = np.polynomial.hermite.hermgauss(200)
    y = x[:, None] - np.sqrt(4 * NU * t) * nodes
    power = -np.cos(np.pi * y) / (2 * np.pi * NU)
    power -= power.max(axis=1, keepdims=True)  # avoids overflow in exp
    f = np.exp(power) * weights
    return -(np.sin(np.pi * y) * f).sum(axis=1) / f.sum(axis=1)


def predict(model, x, t):
    x = torch.tensor(x, dtype=torch.float32).reshape(-1, 1)
    with torch.no_grad():
        return model(x, torch.full_like(x, t)).numpy().flatten()


def l2_error(model):
    """Relative L2 error: 0 = perfect, 1 = as bad as always answering zero."""
    x = np.linspace(-1, 1, 256)
    times = np.linspace(0, 1, 101)
    exact = np.array([exact_solution(x, t) for t in times])
    guess = np.array([predict(model, x, t) for t in times])
    return np.linalg.norm(guess - exact) / np.linalg.norm(exact)


@plt.style.context("dark_background")
def plot_solutions(models, path):
    """u(x) at three moments: exact solution and every model."""
    x = np.linspace(-1, 1, 256)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, t in zip(axes, (0.25, 0.5, 0.99)):
        ax.plot(x, exact_solution(x, t), "w", label="exact")
        for name, model in models.items():
            ax.plot(x, predict(model, x, t), "--", color=COLORS[name], label=name)
        ax.set(title=f"t = {t}", xlabel="x")
    axes[0].set_ylabel("u(x, t)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_heatmaps(models, path):
    """u(x, t) as colours: exact solution and every given model."""
    x = np.linspace(-1, 1, 256)
    times = np.linspace(0, 1, 101)
    maps = {"exact": np.array([exact_solution(x, t) for t in times])}
    for name, model in models.items():
        maps[name] = np.array([predict(model, x, t) for t in times])

    fig, axes = plt.subplots(1, len(maps), figsize=(4 * len(maps), 3.5),
                             sharey=True, layout="constrained")
    for ax, (name, u) in zip(axes, maps.items()):
        # the same colour scale everywhere, so the panels can be compared
        image = ax.pcolormesh(x, times, u, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set(title=name, xlabel="x")
    axes[0].set_ylabel("t")
    fig.colorbar(image, ax=axes, label="u(x, t)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


@plt.style.context("dark_background")
def plot_curves(histories, path):
    """Training (solid) and validation (dashed) loss of every model."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, history in histories.items():
        ax.semilogy(history["step"], history["train"], color=COLORS[name], label=name)
        ax.semilogy(history["step"], history["val"], "--", color=COLORS[name])
    ax.set(xlabel="step", ylabel="loss", title="solid = training, dashed = validation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
