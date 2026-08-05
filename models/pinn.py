import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import qmc

#ensuring repeatibility of results by setting random seeds for both PyTorch and NumPy. 
torch.manual_seed(0)
np.random.seed(0)

nu = 0.01 / np.pi

'''
The code is training neural network to approximate a solution u(x,t) of a partial differential equation (PDE) - Burgers equation.
The goal is to minimize a loss that measures how well the learned function satisfies the equation and its initial and boundary conditions. 
'''
class ClassicalPINN(nn.Module):
    #architecture of the neural network: 2 input neurons (x and t), several hidden layers with Tanh activation, and 1 output neuron (u).
    def __init__(self, hidden=20, layers=3): #20 neurons in each layer (3 layers)
        super().__init__()
        modules = [nn.Linear(2, hidden), nn.Tanh()] #Tanh activation function is used for non-linearity, tanh(z) = (e^z − e^-z) / (e^z + e^-z), infinite differentiable, smooth, and bounded between -1 and 1. It is a good choice for approximating smooth functions like solutions to PDEs.
        for _ in range(layers - 1):
            modules += [nn.Linear(hidden, hidden), nn.Tanh()]
        modules += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*modules)
        self._init_weights()
    #weights inicialization
    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    #data flow
    def forward(self, x, t):
        inp = torch.cat([x, t], dim=1)
        return self.net(inp)

#checking the network guess breaks the differential equation, initial conditions, and boundary conditions. The residual is computed as f = u_t + u * u_x - nu * u_xx, where u_t is the time derivative, u_x is the spatial derivative, and u_xx is the second spatial derivative. The function returns the residual f.
def pde_residual(model, x, t):
    #computational graph 
    x.requires_grad_(True)
    t.requires_grad_(True)
    u = model(x, t) #forward pass to get the predicted solution u(x,t); network is guessing the solution to the PDE at the collocation points (x,t).

    u_x, u_t = torch.autograd.grad(u, [x, t], grad_outputs=torch.ones_like(u), create_graph=True)
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0] #second derivative of u with respect to x

    f = u_t + u * u_x - nu * u_xx #Burgers equation residual
    return f #returning tensor f, which measures how well the predicted solution satisfies the PDE at the collocation points. The goal of training is to minimize this residual along with the losses from initial and boundary conditions.

#generating training points: PDE, initial conditions, and boundary conditions. 
def sample_points_lhs(n_f=10000, n_ic=100, n_bc=100):
    #Latin Hypercube Sampling for collocation points in the domain (x,t) ∈ [-1,1] x [0,1], even coverage of space
    sampler = qmc.LatinHypercube(d=2, seed=0)
    sample = sampler.random(n=n_f)
    x_f = torch.tensor(sample[:, 0:1] * 2 - 1, dtype=torch.float32)
    t_f = torch.tensor(sample[:, 1:2], dtype=torch.float32)
    #initial condition points: u(x,0) = -sin(pi*x) for x in [-1,1]
    x_ic = torch.tensor(np.random.uniform(-1, 1, (n_ic, 1)), dtype=torch.float32)
    t_ic = torch.zeros(n_ic, 1) 
    u_ic = -torch.sin(np.pi * x_ic) 

    #boundary condition points: x=-1 and x=1, t in [0,1]
    t_bc = torch.tensor(np.random.uniform(0, 1, (n_bc, 1)), dtype=torch.float32)
    x_bc_left = -torch.ones(n_bc, 1) #left boundary x=-1
    x_bc_right = torch.ones(n_bc, 1) #right boundary x=1

    return x_f, t_f, x_ic, t_ic, u_ic, x_bc_left, x_bc_right, t_bc #returning eight tensors: collocation points for PDE, initial condition points, and boundary condition points. 


def compute_loss(model, x_f, t_f, x_ic, t_ic, u_ic, x_bc_l, x_bc_r, t_bc,
                  w_pde=1.0, w_ic=1.0, w_bc=1.0):

    #physics-informed loss
    f_pred = pde_residual(model, x_f, t_f) 
    loss_pde = torch.mean(f_pred ** 2) #MSE

    #initial condition loss
    u_ic_pred = model(x_ic, t_ic)
    loss_ic = torch.mean((u_ic_pred - u_ic) ** 2) 

    #boundary condition loss
    #u(-1,t) = u(1,t) = 0
    u_bc_l = model(x_bc_l, t_bc)
    u_bc_r = model(x_bc_r, t_bc)
    loss_bc = torch.mean(u_bc_l ** 2) + torch.mean(u_bc_r ** 2)

    total = w_pde * loss_pde + w_ic * loss_ic + w_bc * loss_bc
    return total, loss_pde.item(), loss_ic.item(), loss_bc.item()


def train(model, epochs_adam=3000, epochs_lbfgs=500, lr=1e-3, n_f=10000, n_ic=100, n_bc=100):
    
    x_f, t_f, x_ic, t_ic, u_ic, x_bc_l, x_bc_r, t_bc = sample_points_lhs(n_f=n_f, n_ic=n_ic, n_bc=n_bc)
 
    #Adam
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for epoch in range(epochs_adam):
        optimizer.zero_grad()
        loss, l_pde, l_ic, l_bc = compute_loss(model, x_f, t_f, x_ic, t_ic, u_ic, x_bc_l, x_bc_r, t_bc)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if epoch % 500 == 0:
            print(f"[Adam] epoch {epoch}: loss={loss.item():.6f} (pde={l_pde:.6f}, ic={l_ic:.6f}, bc={l_bc:.6f})")
 
    #L-BFGS
    if epochs_lbfgs and epochs_lbfgs > 0:
        optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=epochs_lbfgs,
                                              history_size=50, line_search_fn="strong_wolfe")
 
        def closure():
            optimizer_lbfgs.zero_grad()
            loss, _, _, _ = compute_loss(model, x_f, t_f, x_ic, t_ic, u_ic, x_bc_l, x_bc_r, t_bc)
            loss.backward()
            return loss
 
        optimizer_lbfgs.step(closure)
    final_loss, l_pde, l_ic, l_bc = compute_loss(model, x_f, t_f, x_ic, t_ic, u_ic, x_bc_l, x_bc_r, t_bc)
    print(f"[L-BFGS] final loss={final_loss.item():.6f} (pde={l_pde:.6f}, ic={l_ic:.6f}, bc={l_bc:.6f})")

    return losses


def plot_solution(model, title="Classical PINN"):
    x = np.linspace(-1, 1, 256)
    t = np.linspace(0, 1, 100)
    X, T = np.meshgrid(x, t)
    x_flat = torch.tensor(X.flatten(), dtype=torch.float32).unsqueeze(1)
    t_flat = torch.tensor(T.flatten(), dtype=torch.float32).unsqueeze(1)

    with torch.no_grad():
        u_pred = model(x_flat, t_flat).numpy().reshape(X.shape)

    plt.figure(figsize=(6, 5))
    plt.pcolormesh(X, T, u_pred, cmap='RdBu', shading='auto')
    plt.colorbar(label='u(x,t)')
    plt.xlabel('x')
    plt.ylabel('t')
    plt.title(title)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    model = ClassicalPINN()
    losses = train(model)
    plot_solution(model, title="Classical PINN")