import numpy as np
import torch
import matplotlib.pyplot as plt

# Physical basis (Schuld, Sweke & Meyer, [4]): each encoding gate is a rotation
# exp(-i*x*G/2), where G is a Hermitian Pauli operator with eigenvalues {+1,-1}.
# After such a gate, any measured expectation value is an exact, truncated
# Fourier series in x:
#   f(x) = sum_{omega in Omega} c_omega * exp(i*omega*x)
# The frequency spectrum Omega depends only on the encoding generators' eigenvalues,
# not on the trainable gates. One Pauli rotation contributes {-1, 0, +1}. 
# Encoding x in parallel on n_qubits, and repeating the whole
# encoding n_reuploads times (data re-uploading), each add their frequencies:
#   max(Omega) <= n_qubits * n_reuploads
# The trainable RY/CNOT block only reshapes the coefficients c_omega inside
# this fixed band. It cannot extend Omega beyond this bound.

def analyze_fourier_spectrum(qapinn_model, t_values=(0.25, 0.5, 0.75, 0.99), n_points=256,
                              show=True, save_path="fourier_spectrum.png"):
    n_qubits = qapinn_model.q_layer.n_qubits
    n_reuploads = qapinn_model.q_layer.n_reuploads
    theoretical_degree = n_qubits * n_reuploads

    results = {}
    fig, axes = plt.subplots(len(t_values), n_qubits,
                              figsize=(3.2 * n_qubits, 3 * len(t_values)), squeeze=False)

    for row, t_fixed in enumerate(t_values):
        #sweep x over its full natural period (2*pi), not the physical domain [-1,1]:
        #a Fourier series is only well resolved by sampling a complete period of it,
        #and RY(x)/RZ(t) are 2*pi-periodic in their argument regardless of what physical
        #range x happens to take during PDE training
        x_period = torch.linspace(0, 2 * np.pi, n_points)
        t_vals = torch.full((n_points,), float(t_fixed))
        inp = torch.stack([x_period, t_vals], dim=1)

        with torch.no_grad():
            q_out = qapinn_model.q_layer(inp).numpy()

        results[t_fixed] = {}
        measured_per_qubit = []
        for i in range(n_qubits):
            signal = q_out[:, i]
            #discrete Fourier transform of one full period turns the sampled signal
            #into its constituent frequency components; |.| discards phase, keeping
            #only how much power sits at each integer frequency
            spectrum = np.abs(np.fft.rfft(signal))
            freqs = np.arange(len(spectrum))
            results[t_fixed][i] = (freqs, spectrum)

            n_show = min(len(spectrum), theoretical_degree + 5)
            ax = axes[row, i]
            ax.stem(freqs[:n_show], spectrum[:n_show], basefmt=" ")
            ax.axvline(theoretical_degree, color="red", linestyle="--",
                       label=f"bound={theoretical_degree}" if (row == 0 and i == 0) else None)
            ax.set_title(f"qubit {i}, t={t_fixed}", fontsize=9)
            if row == len(t_values) - 1:
                ax.set_xlabel("frequency")

            window = spectrum[1:theoretical_degree + 5] if len(spectrum) > 1 else spectrum
            if window.size:
                peak = window.max()
                sig = np.where(window > 0.02 * peak)[0] + 1
                measured_per_qubit.append(int(sig.max()) if sig.size else 0)
            else:
                measured_per_qubit.append(0)

        measured = max(measured_per_qubit) if measured_per_qubit else 0
        print(f"t={t_fixed}: theoretical degree bound={theoretical_degree}, "
              f"measured max significant degree={measured}")

    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Fourier spectrum of the trained quantum layer "
                 f"({n_qubits} qubits x {n_reuploads} reuploads)\n"
                 f"(swept over the encoding's natural period 2π, NOT over the physical x domain)")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"saved {save_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)

    #The PDE is trained on x in [-1,1], but RY(x) repeats every 2*pi in x. So the
    #training domain only ever samples this fraction of one full period. The model
    #never sees the rest of the periodic function it is capable of representing,
    #part of the Fourier degree bound derived above goes unused during PDE training.
    physical_domain_width = 2.0
    natural_period = 2 * np.pi
    coverage = physical_domain_width / natural_period
    print(f"\nNOTE: the physical training domain x in [-1,1] covers only "
          f"{coverage:.1%} of one natural period of the RY(x) encoding gates.\n"
          f"During training on Burgers' equation, the model does NOT use its full\n"
          f"available frequency range -- consider rescaling x before encoding\n"
          f"(e.g. x_scaled = x * pi instead of raw x) so the physical domain\n"
          f"covers the full 2*pi period.")

    return results

if __name__ == "__main__":
    from qapinn import QAPINN
    qmodel = QAPINN(n_qubits=4, n_reuploads=1)
    analyze_fourier_spectrum(qmodel, t_values=(0.25, 0.99), show=False)
