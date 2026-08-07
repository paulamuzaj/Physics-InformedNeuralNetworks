import torch
import torch.nn as nn
import pennylane as qml

n_qubits = 4
n_reuploads = 1 

'''
In quantum layer gate rotation angles as weights
'''

class QuantumLayer(nn.Module):
    """
    Quantum layer (VQC) replacing the first hidden layer (Fig. 1).
    Encoding: RY(x), RZ(t) on each qubit (angle encoding), repeated
    n_reuploads times (data re-uploading, [4]), with two 
    training layers RY (separated with CNOT) each time. 
    Measurement: PauliZ on each qubit (observables list).
    The rest of architecture (fc2, fc3, fc_out) and loss function are the same as in ClassicalPINN.
    """

    def __init__(self, n_qubits=n_qubits, n_reuploads=n_reuploads):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_reuploads = n_reuploads
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(x, t, weights):
            #weights shape: (n_reuploads, 2, n_qubits)
            for rep in range(n_reuploads):
                for q in range(n_qubits):
                    #angle encoding
                    qml.RY(x, wires=q)
                    qml.RZ(t, wires=q)

                #training layer
                for q in range(n_qubits):
                    qml.RY(weights[rep, 0, q], wires=q)
                #entangling layer
                for q in range(n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                #training layer
                for q in range(n_qubits):
                    qml.RY(weights[rep, 1, q], wires=q)

            #expectation value of spin along the Z axis, ,,collapses" the quantum state to either +1 or -1, 
            # which is then used as input to the next layer of the neural network.
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        
        self.circuit = circuit
        self.weights = nn.Parameter(0.1 * torch.randn(n_reuploads, 2, n_qubits))

    #Splits the (N,2) input into x and t, runs the circuit in batch, stacks the list of outputs into an (N, n_qubits) tensor, and casts the dtype to float32.
    def forward(self, inp):
        x = inp[:, 0]
        t = inp[:, 1]
        out = self.circuit(x, t, self.weights)  #a list of n_qubits tensors, each of shape (N,)
        out = torch.stack(out, dim=-1)  #(N, n_qubits)

        return out.to(inp.dtype)


#Thin factory wrapper around QuantumLayer, kept as its own named function rather than
#instantiating QuantumLayer directly inside QAPINN. This gives one fixed call site to
#change if the quantum-layer implementation is ever swapped (different ansatz,
#different encoding) without touching QAPINN's own __init__.
def build_quantum_layer(n_qubits=n_qubits, n_reuploads=n_reuploads):
    return QuantumLayer(n_qubits=n_qubits, n_reuploads=n_reuploads)


class QAPINN(nn.Module):
    """
    Hybrid PINN: same 4-affine-map stack as ClassicalPINN, except the first
    hidden layer (Linear(2,hidden)+Tanh) is replaced by the VQC above.
    """

    def __init__(self, n_qubits=n_qubits, n_reuploads=n_reuploads, hidden=20):
        super().__init__()
        self.n_qubits = n_qubits
        self.q_layer = build_quantum_layer(n_qubits, n_reuploads)
        self.fc2 = nn.Linear(n_qubits, hidden)   # n_qubits -> hidden: re-expand after the circuit's narrow output
        self.fc3 = nn.Linear(hidden, hidden)     # hidden -> hidden: same as ClassicalPINN's 3rd hidden layer
        self.fc_out = nn.Linear(hidden, 1)       # hidden -> 1: same output layer as ClassicalPINN
        self.act = nn.Tanh()

    #Same (x,t) -> h0 concatenation as ClassicalPINN.forward, then the same chain of
    #affine-map-plus-Tanh steps, except the first affine map is q_layer (a quantum
    #circuit) instead of nn.Linear(2, hidden).
    def forward(self, x, t):
        inp = torch.cat([x, t], dim=1)
        q_out = self.act(self.q_layer(inp))
        h = self.act(self.fc2(q_out))
        h = self.act(self.fc3(h))
        return self.fc_out(h)


if __name__ == "__main__":
    from pinn import pde_residual, compute_loss, sample_points_lhs, plot_solution 

    qmodel = QAPINN(n_qubits=n_qubits, n_reuploads=n_reuploads)

    x_f, t_f, x_ic, t_ic, u_ic, x_bc_l, x_bc_r, t_bc = sample_points_lhs(n_f=2000, n_ic=100, n_bc=100)
    optimizer_q = torch.optim.Adam(qmodel.parameters(), lr=1e-3)

    losses_q = []
    for epoch in range(1000): 
        optimizer_q.zero_grad()
        loss, l_pde, l_ic, l_bc = compute_loss(qmodel, x_f, t_f, x_ic, t_ic, u_ic, x_bc_l, x_bc_r, t_bc)
        loss.backward()
        optimizer_q.step()
        losses_q.append(loss.item())
        if epoch % 100 == 0:
            print(f"[QAPINN] epoch {epoch}: loss={loss.item():.6f} (pde={l_pde:.6f}, ic={l_ic:.6f}, bc={l_bc:.6f})")

    plot_solution(qmodel, title=f"QAPINN ({n_qubits} qubits, {n_reuploads} reuploads)")