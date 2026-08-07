import numpy as np
import torch
import matplotlib.pyplot as plt

from qapinn import QuantumLayer

#Gradient descent needs the gradient to point somewhere useful. If, across many random
#starting weights, the gradient of the output with respect to a given parameter is
#essentially always close to zero, the loss surface is almost flat almost everywhere around a typical starting
#point. There is no informative direction to descend, regardless of which specific
#random point training happens to start from. Tracking Var(gradient) as qubit count
#grows is a direct, measurable proxy for this: a variance that keeps shrinking as
#qubits are added means the circuit becomes harder to train purely because of its
#size, independent of the PDE problem it is meant to solve.

def test_barren_plateau(qubit_range=(2, 3, 4, 5, 6), n_trials=100, n_reuploads=1,
                         fixed_input=(0.5, 0.5), show=True, save_path="barren_plateau.png"):
    variances = []
    #input is held fixed across all trials and qubit counts: the question here is how
    #the weight landscape behaves for a given input, so the input itself must not be a
    #second source of variation mixed into the measured variance
    x_fixed = torch.tensor(float(fixed_input[0]))
    t_fixed = torch.tensor(float(fixed_input[1]))
    inp = torch.stack([x_fixed, t_fixed]).unsqueeze(0)  # (1, 2)

    for nq in qubit_range:
        grads = []
        for _ in range(n_trials):
            #independent random circuit for every trial, each trial is one
            #independent sample of where would training have started from
            qlayer = QuantumLayer(n_qubits=nq, n_reuploads=n_reuploads)
            with torch.no_grad():
                qlayer.weights.copy_(torch.empty_like(qlayer.weights).uniform_(0, 2 * np.pi))

            #gradient of the summed output w.r.t. one representative weight
            #(weights[0,0,0]).
            out = qlayer(inp).sum()
            grad = torch.autograd.grad(out, qlayer.weights)[0]
            grads.append(grad[0, 0, 0].item())

        #variance across the n_trials independent random starts
        # the quantity that actually signals a barren plateau, 
        #not the gradient's mean (which is ~0 by symmetry regardless of trainability)
        var = float(np.var(grads))
        variances.append(var)
        print(f"qubits={nq}, var(grad)={var:.2e}")

    fig, ax = plt.subplots()
    #log scale: barren-plateau variance decay is expected to be exponential in qubit
    #count, which only reads as a straight line on a log axis
    ax.semilogy(list(qubit_range), variances, 'o-')
    ax.set_xlabel('number of qubits')
    ax.set_ylabel('gradient variance (log scale)')
    ax.set_title(f'Barren plateau test (circuit from qapinn.py, n_reuploads={n_reuploads})')
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"saved {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return list(qubit_range), variances


if __name__ == "__main__":
    test_barren_plateau(show=False)
