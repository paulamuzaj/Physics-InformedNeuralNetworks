"""
Trains both models (classical PINN and hybrid QAPINN) on the Burgers'
equation, saves their weights as checkpoints, and runs the
explainability diagnostics (spectral complexity, Fourier spectrum, barren
plateau, and an optional multi-qubit comparison) against the trained
weights.
"""
import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_ROOT, "models"))
sys.path.insert(0, os.path.join(_ROOT, "analysis"))

from pinn import ClassicalPINN, train, plot_solution
from qapinn import QAPINN
from complexity import compare_complexity
from fourier import analyze_fourier_spectrum
from barren_plateau import test_barren_plateau

CKPT_DIR = "checkpoints"

def _qubit_list(s):
    """argparse type for --qubit-sweep: parses '3,4,5' into (3,4,5), with a clean
    argparse-style error instead of a raw ValueError on malformed input."""
    try:
        return tuple(int(q.strip()) for q in s.split(",") if q.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integers, e.g. '3,4,5', got: {s!r}")


def get_args():
    """
    Training budget for both models.
    """
    p = argparse.ArgumentParser(description="Train cPINN/QAPINN and run explainability analysis")
    p.add_argument("--n-qubits", type=int, default=4, help="qubits in the QAPINN circuit")
    p.add_argument("--n-reuploads", type=int, default=1, help="data re-upload repeats")
    p.add_argument("--epochs-adam-classical", type=int, default=3000, help="cPINN Adam steps")
    p.add_argument("--epochs-lbfgs-classical", type=int, default=500, help="cPINN L-BFGS iterations")
    p.add_argument("--epochs-adam-quantum", type=int, default=300, help="QAPINN Adam steps")
    p.add_argument("--epochs-lbfgs-quantum", type=int, default=0,
                    help="QAPINN L-BFGS iterations (0=off). Set >0 with matching "
                         "--nf-quantum/--epochs-adam-quantum for a fair vs. cPINN comparison.")
    p.add_argument("--nf-classical", type=int, default=10000, help="cPINN collocation points")
    p.add_argument("--nf-quantum", type=int, default=500,
                    help="QAPINN collocation points (smaller: quantum simulation is slow)")
    p.add_argument("--skip-training", action="store_true",
                    help="load from checkpoints/ instead of retraining")
    p.add_argument("--skip-plots", action="store_true",
                    help="skip solution plots (for headless environments)")
    p.add_argument("--qubit-sweep", type=_qubit_list, default=None,
                    help="e.g. '3,4,5': compare QAPINN across qubit counts, Fig. 2 "
                         "style. No ground-truth/GAAF-PINN baseline available.")
    return p.parse_args()


def get_or_train(model, ckpt_name, train_kwargs, skip_training):
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
    if skip_training and os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, weights_only=True))
        print(f"[{ckpt_name}] loaded checkpoint from {ckpt_path}")
        return model
    train(model, **train_kwargs)
    torch.save(model.state_dict(), ckpt_path)
    print(f"[{ckpt_name}] saved checkpoint to {ckpt_path}")
    return model


def compare_qubit_sweep(cmodel, qubit_counts=(3, 4, 5), n_reuploads=1,
                         t_values=(0.25, 0.5, 0.75, 0.99), n_x=256,
                         epochs_adam=300, epochs_lbfgs=0, n_f=500, skip_training=False,
                         save_path="qubit_sweep.png"):

    x = np.linspace(-1, 1, n_x)
    x_t = torch.tensor(x, dtype=torch.float32).unsqueeze(1)

    qmodels = {}
    for nq in qubit_counts:
        qm = QAPINN(n_qubits=nq, n_reuploads=n_reuploads)
        get_or_train(
            qm, f"qapinn_{nq}q.pt",
            dict(epochs_adam=epochs_adam, epochs_lbfgs=epochs_lbfgs, n_f=n_f),
            skip_training,
        )
        qmodels[nq] = qm

    fig, axes = plt.subplots(len(t_values), len(qubit_counts),
                              figsize=(3.4 * len(qubit_counts), 2.8 * len(t_values)),
                              sharex=True, sharey=True, squeeze=False)

    with torch.no_grad():
        for row, t_fixed in enumerate(t_values):
            t_t = torch.full((n_x, 1), float(t_fixed))
            u_c = cmodel(x_t, t_t).numpy().flatten()
            for col, nq in enumerate(qubit_counts):
                u_q = qmodels[nq](x_t, t_t).numpy().flatten()
                ax = axes[row][col]
                ax.plot(x, u_c, "--", color="tab:red", label="cPINN")
                ax.plot(x, u_q, ":", color="tab:green", label="QAPINN")
                ax.set_ylim(-1.15, 1.15)
                ax.grid(True, alpha=0.25)
                if row == 0:
                    ax.set_title(f"{nq}-qubit")
                if col == 0:
                    ax.set_ylabel(f"t = {t_fixed}\nu(x)")
                if row == len(t_values) - 1:
                    ax.set_xlabel("x")

    axes[0][0].legend(fontsize=8, loc="upper right")
    fig.suptitle("cPINN vs QAPINN across qubit counts\n"
                  "(no ground-truth / GAAF-PINN reference in this project)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    print(f"saved {save_path}")
    plt.close(fig)
    return qmodels


def main():
    args = get_args()

    # 1. Classical baseline: plain MLP, full collocation budget (10,000 points).
    print("1. Training cPINN")
    model = ClassicalPINN()
    get_or_train(
        model, "cpinn.pt",
        dict(epochs_adam=args.epochs_adam_classical, epochs_lbfgs=args.epochs_lbfgs_classical,
             n_f=args.nf_classical),
        args.skip_training,
    )

    # 2. Hybrid model: same pipeline, first hidden layer replaced by a VQC.
    # Trained with a smaller budget (fewer epochs, fewer points, no L-BFGS)
    # because the simulated quantum circuit is far more expensive per step.
    print("\n2. Training QAPINN")
    qmodel = QAPINN(n_qubits=args.n_qubits, n_reuploads=args.n_reuploads)
    get_or_train(
        qmodel, f"qapinn_{args.n_qubits}q.pt",
        dict(epochs_adam=args.epochs_adam_quantum, epochs_lbfgs=args.epochs_lbfgs_quantum,
             n_f=args.nf_quantum),
        args.skip_training,
    )

    if not args.skip_plots:
        plot_solution(model, title="cPINN")
        plot_solution(qmodel, title=f"QAPINN ({args.n_qubits} qubits, {args.n_reuploads} reuploads)")

    # 3. Model-capacity proxy: product of per-layer spectral norms, computed
    # on the trained weights above.
    print("\n3. Spectral complexity (norm-based)")
    compare_complexity(model, qmodel)

    # 4. Expressivity of the trained quantum layer: measured Fourier degree
    # vs. the theoretical bound implied by qubit count and data re-uploads.
    print("\n 4. Fourier spectrum of the quantum layer (on TRAINED weights)")
    analyze_fourier_spectrum(qmodel, t_values=(0.25, 0.5, 0.75, 0.99), show=False)

    # 5. Trainability diagnostic: gradient variance of the qapinn.py circuit
    # across increasing qubit counts.
    print("\n5. Barren plateau (circuit from qapinn.py)")
    test_barren_plateau(qubit_range=(2, 3, 4, 5, 6), n_reuploads=args.n_reuploads, show=False)

    if args.qubit_sweep:
        print(f"\n6. Qubit-count comparison {args.qubit_sweep} (layout as in task Fig. 2)")
        compare_qubit_sweep(
            model, qubit_counts=args.qubit_sweep, n_reuploads=args.n_reuploads,
            epochs_adam=args.epochs_adam_quantum, epochs_lbfgs=args.epochs_lbfgs_quantum,
            n_f=args.nf_quantum, skip_training=args.skip_training,
        )

    print("\nDone. Plots saved as: fourier_spectrum.png, barren_plateau.png"
          + (", qubit_sweep.png" if args.qubit_sweep else ""))


if __name__ == "__main__":
    main()
