# Physics-Informed Neural Networks: Classical vs. Quantum-Assisted (QAPINN)

Comparing a classical Physics-Informed Neural Network (PINN) against a hybrid
quantum-classical variant (QAPINN), where the first hidden layer is replaced
by a variational quantum circuit (VQC). Both models are trained to solve the
1D viscous Burgers' equation without a mesh and without precomputed solution
data, and are then analyzed with three explainability diagnostics
(spectral complexity, Fourier expressivity, barren-plateau trainability) to
characterize what the quantum layer actually changes.

Full write-up, equations, and results: see the accompanying report
(`report.pdf` / `report.tex`).

## What's in this repository

```
models/
  pinn.py        Classical PINN: architecture, PDE residual (autodiff),
                  loss, training loop, solution plot
  qapinn.py       QAPINN: same pipeline, first hidden layer replaced by a
                  variational quantum circuit (PennyLane)
analysis/
  complexity.py       Spectral-complexity comparison (product of per-layer
                       spectral norms, a Lipschitz/generalization proxy)
  fourier.py          Fourier-spectrum analysis of the trained quantum layer
                       vs. its theoretical expressivity bound
  barren_plateau.py   Gradient-variance (barren-plateau) trainability scan
                       across qubit counts
main.py           Entry point: trains both models, saves/loads checkpoints,
                  runs all three diagnostics, and (optionally) sweeps QAPINN
                  across several qubit counts
requirements.txt  Pinned dependencies
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements.txt
```

Requires Python 3.11+. Key dependencies: PyTorch, PennyLane, SciPy, NumPy,
Matplotlib (see `requirements.txt` for pinned versions).

## Usage

Run the full pipeline with default settings (trains both models from scratch):

```bash
python main.py
```

Useful flags:

```bash
python main.py --skip-training          # load trained weights from checkpoints/ instead
python main.py --skip-plots             # skip interactive solution plots (headless environments)
python main.py --qubit-sweep 3,4,5      # compare QAPINN across qubit counts
python main.py --epochs-lbfgs-quantum 500 --nf-quantum 10000  # compute-matched QAPINN run
python main.py --help                   # full list of options
```

Outputs: trained weights in `checkpoints/`, diagnostic plots
(`fourier_spectrum.png`, `barren_plateau.png`, and `qubit_sweep.png` if
`--qubit-sweep` is used) in the project root.

Individual modules (`models/pinn.py`, `models/qapinn.py`,
`analysis/complexity.py`, `analysis/fourier.py`,
`analysis/barren_plateau.py`) can also be run standalone for a quick
smoke test on freshly initialized (untrained) models; see each file's
`if __name__ == "__main__":` block.

## Sources and tools

- [1] Zheyuan Hu, Ameya D. Jagtap, George Em Karniadakis, and Kenji
  Kawaguchi. "When do extended physics-informed neural networks (XPINNs)
  improve generalization?" SIAM Journal on Scientific Computing,
  44(5):A3158-A3182, 2022. (Norm-based / spectral-complexity
  generalization bound used in `analysis/complexity.py`.)
- [2] Maziar Raissi, Paris Perdikaris, and George Em Karniadakis. "Physics
  informed deep learning (part I): Data-driven solutions of nonlinear
  partial differential equations," 2017. (The PINN formulation this
  project is built on.)
- [3] "Effect of data encoding on the expressive power of variational
  quantum-machine-learning models," Phys. Rev. A (Schuld, Sweke & Meyer).
  (Data re-uploading and the Fourier-spectrum expressivity bound used in
  `models/qapinn.py` and `analysis/fourier.py`.)
- [4] McClean, Boixo, Smelyanskiy, Babbush & Neven. "Barren plateaus in
  quantum neural network training landscapes," Nature Communications 9,
  4812 (2018). (Barren-plateau diagnostic methodology used in
  `analysis/barren_plateau.py`.)
- QAPINN architecture (VQC replacing a classical PINN's first hidden
  layer) and benchmark setup: WISER Global Quantum+AI Program 2026
  challenge brief (WISER x BQP).
- Implemented with PyTorch (autodiff, training), PennyLane (variational
  quantum circuit simulation), SciPy (Latin Hypercube Sampling), and
  Matplotlib (visualization).

## Limitations

Single benchmark equation (Burgers'), unequal training budget between the
two models by default, and no analytical ground-truth or GAAF-PINN
baseline.

## Author

Paulina Muzaj — paula.muzaj@gmail.com
