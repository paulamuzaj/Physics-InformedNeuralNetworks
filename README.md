# Physics-Informed Neural Network for the Burgers equation

A neural network (PINN) learns to solve

```
u_t + u*u_x - nu*u_xx = 0,   nu = 0.01/pi,   x in [-1, 1],   t in [0, 1]
u(x, 0) = -sin(pi*x),        u(-1, t) = u(1, t) = 0
```

The network never sees the solution. It is trained only to satisfy the equation, the initial condition and the boundary conditions.

The second part checks what happens when the first hidden layer is replaced by a small variational quantum circuit (QAPINN).

Built with PyTorch and PennyLane.

## Files

```
models/pinn.py        PINN: network, equation, loss, training
models/qapinn.py      the same network with a quantum first layer (VQC)
analysis/evaluate.py  exact solution, L2 error, plots
tune.py               chooses the training budget by validation loss
main.py               trains and compares all models
```

Start reading from `models/pinn.py`.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py                # trains missing models, loads the rest
python main.py --retrain      # trains everything again
```

Weights are saved in `checkpoints/`, plots in `results/`. The training budget is set in `CONFIG` in `main.py`.

`tune.py` trains the PINN with six small budgets and compares their loss on new points (validation). Of these six, 1000 points and 500 L-BFGS steps had the lowest validation loss. This is not the best possible budget for the PINN: larger ones were not compared, because training QAPINN with them would take too long.

## What is compared

| Model | First hidden layer |
|---|---|
| PINN | 20 classical neurons |
| small PINN | 4 classical neurons, about as many parameters as QAPINN |
| QAPINN | 4-qubit circuit |
| QAPINN no CNOT | the same circuit without entanglement |

All models get the same number of points and training steps, and each is trained
with 3 random seeds.

- **Training loss**: points used for learning.
- **Validation loss**: new points, never used for learning.
- **L2 error**: difference from the exact solution (0 = perfect, 1 = as bad as
  always answering zero). It is needed because a low loss alone does not
  guarantee a correct solution.

In the circuit, even qubits encode `x` and odd qubits encode `t`, both as
rotations by an angle (`RY(pi*x)`, `RY(pi*t)`).

## Results

Mean of 3 seeds (+- standard deviation for the L2 error):

| Model | Parameters | L2 error | Validation loss | Training time |
|---|---|---|---|---|
| PINN | 921 | 0.227 +- 0.063 | 0.47 | 0.6 min |
| small PINN | 553 | 0.227 +- 0.047 | 0.79 | 0.4 min |
| QAPINN | 549 | 0.195 +- 0.024 | 0.09 | 15.4 min |
| QAPINN no CNOT | 549 | 0.275 +- 0.075 | 0.22 | 15.1 min |

(Three trainings ran at the same time on a CPU, so the times are approximate.)

![Heatmaps](results/heatmaps.png)

![Solutions](results/solutions.png)

![Loss curves](results/loss_curves.png)

- All models find the general shape of the solution. The largest differences are
  near `x = 0`, where the solution becomes very steep.
- With the same training budget, QAPINN has the lowest average error, but the
  results of the models overlap. Three seeds are too few to say that it is better.
- QAPINN trains about 25 times longer in simulation.
- In the plotted runs (seed 0) the validation loss rises during L-BFGS while the training loss still falls. This is overfitting to the training points.

## Limitations

- One equation, one small circuit, three seeds.
- The training budget was chosen for the PINN and then used for every model.
- The budget is small. An earlier PINN trained with a larger budget (one seed,
  different starting weights) reached an L2 error of about 0.12, lower than every
  average in the table.
- There is no early stopping, although the loss curves suggest it could help.
- The quantum circuit is an ideal simulation: no measurement noise and no hardware errors.

## Future work

Estimating outputs from a finite number of shots, simulating noise, and running the trained circuit on a real QPU.

## Sources

- M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics informed deep learning
  (part I)", 2017: the PINN method.
- QAPINN idea and benchmark: WISER Global Quantum+AI Program 2026 challenge
  brief (WISER x BQP).

## Author

Paulina Muzaj — paula.muzaj@gmail.com
