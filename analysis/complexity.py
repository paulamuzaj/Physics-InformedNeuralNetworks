import torch
import torch.nn as nn

from qapinn import QuantumLayer

#For a layer y = tanh(Wx+b), the spectral norm ||W||_2 (largest singular value of W)
#is the Lipschitz constant of the linear map x -> Wx+b: it is the largest factor by
#which the map can stretch any input difference. tanh itself never stretches
#(|tanh'(z)| <= 1 everywhere), so it does not add to this bound. Composing L1-Lipschitz
#and L2-Lipschitz maps gives an (L1*L2)-Lipschitz map, so the product of every layer's
#spectral norm upper-bounds the Lipschitz constant of the whole network. A larger bound
#means the network can realize more violently-changing functions for the same input
#perturbation, a proxy for how large its effective hypothesis space is, independent
#of the raw parameter count.

def quantum_layer_spectral_norm(q_layer):
    #Parameters are gate rotation angles, shape (n_reuploads, 2, n_qubits). 
    #Reshaping this tensor into a 2D (n_qubits, n_reuploads*2) matrix and taking its spectral norm gives a proxy on the same
    #numerical footing as a classical layer's ||W||_2, so the two can be multiplied
    #into one product below.
    w = q_layer.weights.detach()
    w2d = w.reshape(-1, w.shape[-1]).T
    return torch.linalg.matrix_norm(w2d, ord=2).item()


def spectral_complexity(model, include_quantum=True):
    product = 1.0
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            spectral_norm = torch.linalg.matrix_norm(layer.weight, ord=2).item()
            product *= spectral_norm
        elif include_quantum and isinstance(layer, QuantumLayer):
            product *= quantum_layer_spectral_norm(layer)
    return product


def compare_complexity(model, qmodel):
    c_pinn = spectral_complexity(model)
    c_qapinn_classical_only = spectral_complexity(qmodel, include_quantum=False)
    c_qapinn_full = spectral_complexity(qmodel, include_quantum=True)

    print(f"cPINN spectral complexity (product of spectral norms):            {c_pinn:.4f}")
    print(f"QAPINN complexity, classical layers ONLY (naive):                 "
          f"{c_qapinn_classical_only:.4f}  ({100 * c_qapinn_classical_only / c_pinn:.1f}% of cPINN)")
    print(f"QAPINN complexity, FULL incl. quantum layer (correct):            "
          f"{c_qapinn_full:.4f}  ({100 * c_qapinn_full / c_pinn:.1f}% of cPINN)")

    if c_qapinn_full < c_qapinn_classical_only:
        print("\n-> The quantum layer's spectral norm is < 1, so leaving it out "
              "OVERSTATED QAPINN's total complexity (the full estimate is LOWER "
              "than the classical-only part alone suggested).")
    else:
        print("\n-> The quantum layer's spectral norm is > 1, so leaving it out "
              "UNDERSTATED QAPINN's total complexity (the full estimate is HIGHER "
              "than the classical-only part alone suggested).")

    return {
        "cPINN": c_pinn,
        "QAPINN_classical_only": c_qapinn_classical_only,
        "QAPINN_full": c_qapinn_full,
    }


if __name__ == "__main__":
    from pinn import ClassicalPINN
    from qapinn import QAPINN

    model = ClassicalPINN()
    qmodel = QAPINN(n_qubits=4, n_reuploads=1)
    compare_complexity(model, qmodel)
