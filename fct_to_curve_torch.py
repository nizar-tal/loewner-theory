import torch
import numpy as np
import argparse
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from tqdm import tqdm

# ==============================================================================
# == PyTorch Core Calculation Functions
# ==============================================================================

def complex_sqrt_upper_torch(z: torch.Tensor) -> torch.Tensor:
    """
    Computes the principal square root of a complex number, ensuring the 
    imaginary part is non-negative.
    """
    s = torch.sqrt(z)
    mask = s.imag < 0
    s[mask] = -s[mask]
    return s

def f_inverse_torch(w: torch.Tensor, delta: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    """
    Calculates the elementary inverse vertical-slit map using PyTorch tensors.
    """
    inside = (w - delta)**2 - 4.0 * dt
    sqrt_term = complex_sqrt_upper_torch(inside)
    return delta + sqrt_term

def compute_trace_torch(t_values: torch.Tensor, U_values: torch.Tensor,
                        show_progress: bool = True, device: str = 'cpu') -> torch.Tensor:
    """
    Computes the Loewner trace from a driving function using PyTorch.
    """
    N = len(t_values) - 1
    if N <= 0:
        return torch.tensor([0j], dtype=torch.cfloat, device=device)

    t_values = t_values.to(device)
    U_values = U_values.to(device)
    delta_t = torch.diff(t_values)
    z = torch.zeros(N + 1, dtype=torch.cfloat, device=device)

    iterator = range(1, N + 1)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Computing trace on {device.upper()}")

    for k in iterator:
        w = U_values[k].to(torch.cfloat)
        for j in range(k, 0, -1):
            delta = U_values[j]
            dt = delta_t[j - 1]
            w = f_inverse_torch(w, delta, dt)
        z[k] = w

    return z

def calculate_loewner_energy_torch(t_values: torch.Tensor, U_values: torch.Tensor) -> torch.Tensor:
    """
    Calculates the discrete Loewner energy from a driving function using PyTorch.
    """
    if len(t_values) < 2:
        return torch.tensor(0.0, device=t_values.device)

    delta_U = torch.diff(U_values)
    delta_t = torch.diff(t_values)
    delta_t[delta_t == 0] = 1e-9
    energy_sum = torch.sum((delta_U ** 2) / delta_t)
    return 0.5 * energy_sum

def calculate_sle_adaptive_torch(kappa: float, T: float, initial_N: int, eps: float,
                                 max_iter: int, seed: int = None, show_progress: bool = True,
                                 device: str = 'cpu') -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates an SLE trace from scratch using an adaptive time-step algorithm in PyTorch.
    
    Returns:
        A tuple containing (trace, final_t, final_U) as torch.Tensors.
    """
    if seed is not None:
        torch.manual_seed(seed)

    # Generate initial driving function (Brownian motion)
    t_values = torch.linspace(0.0, T, initial_N + 1, device=device)
    dt0 = T / initial_N
    increments = torch.normal(0.0, (kappa * dt0)**0.5, size=(initial_N,), device=device)
    U_values = torch.cat((torch.tensor([0.0], device=device), torch.cumsum(increments, dim=0)))

    # Iteratively refine the curve
    for iteration in range(max_iter):
        print(f"Adaptive iteration {iteration+1}/{max_iter}, intervals={len(t_values)-1}")

        z = compute_trace_torch(t_values, U_values, show_progress=show_progress, device=device)
        jumps = torch.abs(torch.diff(z))
        max_jump = torch.max(jumps) if jumps.numel() > 0 else torch.tensor(0.0)

        print(f"  max jump = {max_jump.item():.4f} (target eps={eps:.4f})")
        if max_jump <= eps:
            print("  Converged.")
            return z, t_values, U_values

        # Refine time steps where the jump is too large
        t_new, U_new = [t_values[0].item()], [U_values[0].item()]
        for i in range(len(t_values) - 1):
            if jumps[i] > eps:
                t_mid = 0.5 * (t_values[i] + t_values[i+1])
                mean = 0.5 * (U_values[i] + U_values[i+1])
                var = kappa * (t_values[i+1] - t_values[i]) / 4.0
                U_mid = torch.normal(mean=mean, std=torch.sqrt(var))
                t_new.extend([t_mid.item(), t_values[i+1].item()])
                U_new.extend([U_mid.item(), U_values[i+1].item()])
            else:
                t_new.append(t_values[i+1].item())
                U_new.append(U_values[i+1].item())
        
        t_values = torch.tensor(t_new, dtype=torch.float32, device=device)
        U_values = torch.tensor(U_new, dtype=torch.float32, device=device)

    print("  Max iterations reached.")
    z = compute_trace_torch(t_values, U_values, show_progress=show_progress, device=device)
    return z, t_values, U_values

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Adaptive SLE Simulation with PyTorch")
    parser.add_argument("--kappa", type=float, default=3, help="SLE parameter (e.g., 8/3, 3, 4, 6)")
    parser.add_argument("--T", type=float, default=2.0, help="Total time for the simulation")
    parser.add_argument("--initial_N", type=int, default=1000, help="Initial number of points")
    parser.add_argument("--eps", type=float, default=0.05, help="Target spatial resolution")
    parser.add_argument("--max_iter", type=int, default=5, help="Maximum number of refinement steps")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--output", type=str, default=None, help="Output file name for the plot")
    args = parser.parse_args()

    # --- Setup ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 Running simulation on device: {device.upper()}")

    # --- Run Simulation ---
    # Call the PyTorch version of the function
    trace_tensor, final_t_tensor, final_U_tensor = calculate_sle_adaptive_torch(
        kappa=args.kappa,
        T=args.T,
        initial_N=args.initial_N,
        eps=args.eps,
        max_iter=args.max_iter,
        seed=args.seed,
        device=device
    )
    print(f"Simulation finished. Final number of points: {len(trace_tensor)}")

    # --- Calculate Energy ---
    # Use the torch function with the final tensors
    energy = calculate_loewner_energy_torch(final_t_tensor, final_U_tensor)
    print(f"Loewner energy of the curve: {energy.item():.4f}")

    # --- Prepare Data for Plotting ---
    # Move tensor to CPU and convert to NumPy array
    trace_np = trace_tensor.cpu().numpy()
    x = trace_np.real
    y = trace_np.imag
    
    # --- Plotting ---
    fig, ax = plt.subplots(figsize=(10, 8))
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    # Create a continuous color map based on time
    colors = np.arange(len(x))
    lc = LineCollection(segments, cmap='viridis', norm=plt.Normalize(0, len(x)))
    lc.set_array(colors)
    lc.set_linewidth(1.5)
    line = ax.add_collection(lc)

    ax.plot(x[0], y[0], 'go', markersize=8, label='Start (z=0)', zorder=3)
    ax.plot(x[-1], y[-1], 'ro', markersize=8, label=f'End (t={args.T})', zorder=3)
    
    cbar = plt.colorbar(line, ax=ax)
    cbar.set_label('Time Step Index')

    ax.set_title(f'Adaptive SLE with κ={args.kappa}, Final Points={len(trace_np)}', fontsize=16)
    ax.set_xlabel('Real Axis', fontsize=12)
    ax.set_ylabel('Imaginary Axis', fontsize=12)
    ax.legend()
    ax.axis('equal')
    ax.grid(True)

    if args.output is None:
        args.output = f'torch_sle_adaptive_kappa{args.kappa}_eps{args.eps}_points{len(trace_np)}.png'
    
    plt.savefig(args.output, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ Plot saved as {args.output}")