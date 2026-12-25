"""Train the models on the Burgers equation and compare them with the exact solution.

python main.py             trains what is missing, loads the rest from checkpoints/
python main.py --retrain   trains everything again
"""
import os
import sys
import time

import numpy as np
import torch

from analysis.evaluate import l2_error, plot_curves, plot_heatmaps, plot_solutions
from models.pinn import PINN, train
from models.qapinn import QAPINN

# the same training budget for every model, chosen by validation loss (see tune.py)
CONFIG = {"adam_steps": 1000, "lbfgs_steps": 500, "n_points": 1000}
SEEDS = (0, 1, 2)

MODELS = {
    "PINN": lambda: PINN(),
    "small PINN": lambda: PINN(first_hidden=4),  # classical layer in place of the circuit
    "QAPINN": lambda: QAPINN(),
    "QAPINN no CNOT": lambda: QAPINN(entangle=False),
}


def get_model(name, seed, retrain=False):
    """Load a trained model, or train and save it."""
    path = f"checkpoints/{name.replace(' ', '_')}_seed{seed}.pt"
    torch.manual_seed(seed)
    model = MODELS[name]()

    if os.path.exists(path) and not retrain:
        saved = torch.load(path)
        if saved["config"] == CONFIG:
            model.load_state_dict(saved["weights"])
            return model, saved

    print(f"training {name}, seed {seed} ...")
    start = time.time()
    history = train(model, seed=seed, **CONFIG)
    saved = {"config": CONFIG, "weights": model.state_dict(),
             "history": history, "minutes": (time.time() - start) / 60}
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(saved, path)
    return model, saved


def main():
    retrain = "--retrain" in sys.argv
    first_models, first_histories = {}, {}  # seed 0 only, for the plots
    rows = []

    for name in MODELS:
        errors, val_losses, minutes = [], [], []
        for seed in SEEDS:
            model, saved = get_model(name, seed, retrain)
            errors.append(l2_error(model))
            val_losses.append(saved["history"]["val"][-1])
            minutes.append(saved["minutes"])
            if seed == SEEDS[0]:
                first_models[name], first_histories[name] = model, saved["history"]
        n_params = sum(p.numel() for p in model.parameters())
        rows.append(f"{name:15} {n_params:6} {np.mean(errors):8.3f} +- {np.std(errors):.3f}"
                    f" {np.mean(val_losses):10.4f} {np.mean(minutes):8.1f}")

    print(f"\n{'model':15} {'params':>6} {'L2 error':>17} {'val loss':>10} {'minutes':>8}")
    print("\n".join(rows))

    os.makedirs("results", exist_ok=True)
    plot_curves(first_histories, "results/loss_curves.png")
    plot_solutions(first_models, "results/solutions.png")
    plot_heatmaps({name: first_models[name] for name in ("PINN", "QAPINN")},
                  "results/heatmaps.png")
    print("\nplots saved in results/")


if __name__ == "__main__":
    main()
