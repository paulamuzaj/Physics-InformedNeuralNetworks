"""QAPINN: a PINN whose first hidden layer is VQC."""
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn


class QuantumLayer(nn.Module):
    """Turns (x, t) into n_qubits numbers from [-1, 1]."""

    def __init__(self, n_qubits=4, entangle=True):
        super().__init__()
        self.weights = nn.Parameter(0.1 * torch.randn(2, n_qubits))

        @qml.qnode(qml.device("default.qubit", wires=n_qubits), diff_method="backprop")
        def circuit(x, t, weights):
            for q in range(n_qubits):
                # even qubits encode x, odd qubits encode t (scaled to angles)
                qml.RY(np.pi * (x if q % 2 == 0 else t), wires=q)
                qml.RY(weights[0, q], wires=q)
            if entangle:
                for q in range(n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            for q in range(n_qubits):
                qml.RY(weights[1, q], wires=q)
            return [qml.expval(qml.PauliZ(q)) for q in range(n_qubits)]

        self.circuit = circuit

    def forward(self, x, t):
        out = self.circuit(x[:, 0], t[:, 0], self.weights)
        return torch.stack(out, dim=1).float()


class QAPINN(nn.Module):
    """Quantum layer, then the same classical layers as in PINN."""

    def __init__(self, n_qubits=4, hidden=20, entangle=True):
        super().__init__()
        self.quantum = QuantumLayer(n_qubits, entangle)
        self.net = nn.Sequential(
            nn.Linear(n_qubits, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x, t):
        return self.net(self.quantum(x, t))
