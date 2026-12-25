"""Choose the training budget using the validation loss (the exact solution is not used)."""
import numpy as np
import torch

from models.pinn import PINN, compute_loss, sample_points, train

ADAM_STEPS = 1000
SEEDS = (0, 1, 2)

# the same new points judge every budget; no model learns from them
val_points = sample_points(2000, seed=999)
results = {}

for n_points in (500, 1000, 2000):
    for lbfgs_steps in (500, 1000):
        losses = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = PINN()
            train(model, ADAM_STEPS, lbfgs_steps, n_points, seed)
            losses.append(compute_loss(model, val_points).item())
        results[n_points, lbfgs_steps] = np.mean(losses)
        print(f"points={n_points:5} lbfgs={lbfgs_steps:5} validation loss={np.mean(losses):.4f}"
              f" +- {np.std(losses):.4f}", flush=True)

best = min(results, key=results.get)
print(f"best: n_points={best[0]}, lbfgs_steps={best[1]}")
