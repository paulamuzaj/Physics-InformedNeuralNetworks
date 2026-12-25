"""Classical PINN for the Burgers equation: u_t + u*u_x - nu*u_xx = 0."""
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import qmc

NU = 0.01 / np.pi


class PINN(nn.Module):
    """Input (x, t) -> three hidden layers -> output u(x, t)."""

    def __init__(self, first_hidden=20, hidden=20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, first_hidden), nn.Tanh(),
            nn.Linear(first_hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


def pde_residual(model, x, t):
    """How much the model breaks the equation at (x, t). Zero = equation satisfied."""
    x.requires_grad_(True)
    t.requires_grad_(True)
    u = model(x, t)
    u_x, u_t = torch.autograd.grad(u.sum(), [x, t], create_graph=True)
    u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
    return u_t + u * u_x - NU * u_xx


def sample_points(n_points, seed):
    """Random points: inside the domain, at t=0 and at the edges x=-1, x=1."""
    inside = qmc.LatinHypercube(d=2, seed=seed).random(n_points)
    inside = torch.tensor(inside, dtype=torch.float32)
    x, t = inside[:, :1] * 2 - 1, inside[:, 1:]

    rng = torch.Generator().manual_seed(seed)
    x_start = torch.rand(100, 1, generator=rng) * 2 - 1
    t_edge = torch.rand(100, 1, generator=rng)
    return x, t, x_start, t_edge


def compute_loss(model, points):
    x, t, x_start, t_edge = points
    edge = torch.ones_like(t_edge)

    loss_pde = (pde_residual(model, x, t) ** 2).mean()
    # initial condition: u(x, 0) = -sin(pi*x)
    u_start = model(x_start, torch.zeros_like(x_start))
    loss_start = ((u_start + torch.sin(np.pi * x_start)) ** 2).mean()
    # boundary condition: u(-1, t) = u(1, t) = 0
    loss_edge = (model(-edge, t_edge) ** 2).mean() + (model(edge, t_edge) ** 2).mean()
    return loss_pde + loss_start + loss_edge


def train(model, adam_steps, lbfgs_steps, n_points, seed):
    """Adam first, then L-BFGS. Returns the training and validation loss curves."""
    train_points = sample_points(n_points, seed)
    val_points = sample_points(n_points, seed + 1000)  # never used for learning
    history = {"step": [], "train": [], "val": []}

    def record(step):
        history["step"].append(step)
        history["train"].append(compute_loss(model, train_points).item())
        history["val"].append(compute_loss(model, val_points).item())

    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(adam_steps):
        if step % 100 == 0:
            record(step)
        adam.zero_grad()
        compute_loss(model, train_points).backward()
        adam.step()
    record(adam_steps)

    lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=100, history_size=50,
                              line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        loss = compute_loss(model, train_points)
        loss.backward()
        return loss

    for step in range(100, lbfgs_steps + 1, 100):
        lbfgs.step(closure)
        record(adam_steps + step)
    return history
