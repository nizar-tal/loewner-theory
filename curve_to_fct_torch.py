import os
import matplotlib
matplotlib.use('Agg')   # headless-safe backend
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from tqdm import tqdm

import numpy as np
import torch

from curve import calculate_sle_adaptive, curve_from_fct

# Device selection: use GPU if available, otherwise CPU.
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Use high precision by default
complex_dtype = torch.complex128
float_dtype = torch.float64

# ---------- utilities ----------
def complex_sqrt_upper(z: torch.Tensor) -> torch.Tensor:
    """
    Return sqrt with branch chosen so result has non-negative imaginary part.
    Works for torch complex tensors (scalar or array).
    """
    if not torch.is_tensor(z):
        # coerce Python complex or numpy to torch tensor first
        z = torch.as_tensor(z, dtype=complex_dtype, device=device)

    s = torch.sqrt(z)  # supports complex tensors
    imag_part = torch.imag(s)

    # If imag_part is a scalar tensor (0-dim), handle separately
    if imag_part.dim() == 0:
        if imag_part.item() < 0:
            s = -s
        return s

    # vectorized handling
    mask = imag_part < 0
    if mask.any():
        # flip sign for entries with negative imag
        s = torch.where(mask, -s, s)
    return s

def make_h_map_from_wk(wk):
    """
    Given wk (complex scalar, torch tensor or Python complex) produce
    (delta, Delta, h_map) where h_map(z) = sqrt((z - delta)^2 + 4*Delta)
    with sqrt branch chosen to have non-negative imaginary part.
    """
    # Ensure wk is torch tensor on device
    if not torch.is_tensor(wk):
        wk = torch.as_tensor(wk, dtype=complex_dtype, device=device)
    else:
        wk = wk.to(device=device, dtype=complex_dtype)

    # Extract real and imag as python floats for capacity computation
    delta = float(torch.real(wk).item())
    im = float(torch.imag(wk).item())

    # capacity must be (Im(wk))^2 / 4
    Delta = (im * im) / 4.0
    if Delta < 0:
        Delta = 0.0

    # create h_map using closed-over delta, Delta (floats); inside uses torch ops
    def h_map(z):
        # z expected to be a torch complex tensor (scalar or tensor)
        if not torch.is_tensor(z):
            z_t = torch.as_tensor(z, dtype=complex_dtype, device=device)
        else:
            z_t = z.to(device=device, dtype=complex_dtype)
        inside = (z_t - delta) * (z_t - delta) + 4.0 * Delta
        return complex_sqrt_upper(inside)

    return delta, Delta, h_map

# ---------- explicit inverse: curve -> driving ----------
def curve_to_driving_explicit(Z, enforce_scaling=True, scale_target=1.0, verbose=True):
    """
    Explicit O(N^2) inverse algorithm (no series blocks) that computes
    (T, U) from an array Z of complex points (Z[0] must be 0).

    Args:
        Z : numpy array length N+1 of complex numbers (Z[0] == 0) OR torch complex tensor
        enforce_scaling : if True scale Z so max(|Z|) ~ scale_target to improve numerical stability.
        scale_target : target maximum modulus after scaling (default 1.0)
        verbose : print progress

    Returns:
        (T, U) torch tensors length N+1 (T[0]=0, U[0]=0) with dtype float_dtype on CPU device
    """
    # Convert to torch complex tensor on the chosen device
    if torch.is_tensor(Z):
        Z_t = Z.to(device=device, dtype=complex_dtype)
    else:
        Z_t = torch.as_tensor(Z, dtype=complex_dtype, device=device)

    if Z_t.numel() < 2:
        return torch.tensor([0.0], dtype=float_dtype, device=device), torch.tensor([0.0], dtype=float_dtype, device=device)

    # check Z[0] == 0
    z0 = Z_t[0]
    if not torch.isclose(z0, torch.zeros_like(z0)):
        raise ValueError("Z[0] must be 0+0j")

    # optional scaling to keep numbers ~ O(1)
    if enforce_scaling:
        maxabs = torch.max(torch.abs(Z_t)).item()
        if maxabs == 0:
            scale = 1.0
        else:
            scale = maxabs / float(scale_target)
        if scale != 1.0 and scale != 0.0:
            Z_t = Z_t / scale
        else:
            scale = 1.0
    else:
        scale = 1.0

    N = Z_t.shape[0] - 1
    U = torch.zeros(N + 1, dtype=float_dtype, device=device)
    T = torch.zeros(N + 1, dtype=float_dtype, device=device)

    # list of h_map functions (callables)
    h_maps = []
    # we will also keep per-step w moduli for possible later use
    w_modulus_history = []

    if verbose:
        print(f"[explicit inverse] N={N}, scaling factor applied = {scale:.6g}")

    for k in tqdm(range(1, N + 1), desc='Computing driving fct'):
        # compute w_k = h_{k-1} o ... o h_1 ( Z[k] )
        current = Z_t[k]
        # apply h1, h2, ... h_{k-1} in order; these are already stored
        for h in h_maps:
            current = h(current)

        w_k = current  # complex torch scalar/tensor
        w_modulus_history.append(float(torch.abs(w_k).item()))

        # numerical checks: imag part should be non-negative for slit tip
        imag_wk = float(torch.imag(w_k).item())
        if imag_wk <= 0:
            if imag_wk < -1e-12:
                # suspicious; warn but continue
                if verbose:
                    print(f"Warning: imag(w_k) negative at k={k}, imag={imag_wk}")
            # clamp tiny negative to zero
            imag_clamped = max(imag_wk, 0.0)
            # construct a clamped complex scalar
            w_k = torch.real(w_k) + (1j * imag_clamped)

        # determine new elementary map h_k from w_k
        delta_k, Delta_k, new_h = make_h_map_from_wk(w_k)

        # append new map
        h_maps.append(new_h)

        # update U and T (remember scaling)
        U[k] = U[k - 1] + delta_k * scale   # U rescales linearly with spatial scale
        T[k] = T[k - 1] + Delta_k * (scale ** 2)   # capacities scale quadratically

    if verbose:
        print("[explicit inverse] done")

    # Return U, T as float tensors on CPU for compatibility with plotting / numpy
    return T.to(device='cpu'), U.to(device='cpu')

# ----------------- main script -----------------
if __name__ == '__main__':
    # parameters
    kappa = 3
    T_total = 1
    initial_N = 5000
    eps = 0.1
    max_iter = 3

    # calculate SLE adaptively (assumed to return numpy arrays as before)
    Z, t_values, U_values = calculate_sle_adaptive(kappa, T_total, initial_N, eps, max_iter, seed=None, show_progress=True)

    # after you compute Z, t_values, U_values
    # choose a reduced subsample if N large (explicit O(N^2) cost).
    max_points_for_explicit = 1000
    N_total = len(Z) - 1
    if N_total > max_points_for_explicit:
        # uniform subsample indices but keep first and last
        idxs = np.linspace(0, N_total, max_points_for_explicit + 1, dtype=int)
        Z_sub_np = Z[idxs]
        t_sub = t_values[idxs]
        U_sub = U_values[idxs]
    else:
        Z_sub_np = Z
        t_sub = t_values
        U_sub = U_values

    # Convert Z_sub to torch and run explicit inverse
    Z_sub_torch = torch.as_tensor(Z_sub_np, dtype=complex_dtype, device=device)
    T_rec_torch, U_rec_torch = curve_to_driving_explicit(Z_sub_torch, enforce_scaling=True, scale_target=1.0, verbose=True)

    # Convert recovered results to numpy for comparisons/plotting
    T_rec = T_rec_torch.cpu().numpy()
    U_rec = U_rec_torch.cpu().numpy()

    # Now compute L2 distance between original and recovered U (align lengths)
    diff = U_sub - U_rec
    distance = np.linalg.norm(diff)
    print(f"[TEST] L2 distance between original U and recovered U (subsampled): {distance:.6e}")

    # Save comparison plot
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "U_recovered_vs_original.png")

    plt.figure(figsize=(8, 4))
    plt.plot(t_sub, U_sub, label="Original U (subsampled)", lw=1)
    plt.plot(t_sub, U_rec, label="Recovered U (explicit inverse)", lw=1)
    plt.xlabel("t")
    plt.ylabel("U(t)")
    plt.legend()
    plt.title(f"Driving function: original vs recovered (L2={distance:.3e})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[TEST] saved U comparison to {png_path}")

    print("[INFO] generating curves for comparison...")

    # get the curves of the original U and the approximated U (curve_from_fct expects numpy)
    z_original = curve_from_fct(U_values, t_values)
    z_recons = curve_from_fct(U_rec, T_rec)

    # save the plots for original
    fig, ax = plt.subplots(figsize=(10, 8))
    x = z_original.real
    y = z_original.imag
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    colors = np.arange(len(x))
    lc = LineCollection(segments, cmap='viridis', norm=plt.Normalize(0, len(x)))
    lc.set_array(colors)
    lc.set_linewidth(1.5)
    line = ax.add_collection(lc)
    ax.plot(x[0], y[0], 'go', markersize=10, label='Start (z=0)', zorder=3)
    ax.plot(x[-1], y[-1], 'ro', markersize=10, label=f'End (t={T_total})', zorder=3)
    cbar = plt.colorbar(line, ax=ax)
    cbar.set_label('Time Step Index')
    ax.set_title(f'Adaptive original SLE with κ={kappa}, Final Points={len(z_original)}', fontsize=16)
    ax.set_xlabel('Real Axis', fontsize=12)
    ax.set_ylabel('Imaginary Axis', fontsize=12)
    ax.legend()
    ax.axis('equal')
    ax.grid(True)
    ax.autoscale_view()
    output = f'curve_original_points{len(z_original)}.png'
    png_path = os.path.join(out_dir, output)
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved as {output}")

    # save the plots for reconstructed
    fig, ax = plt.subplots(figsize=(10, 8))
    x = z_recons.real
    y = z_recons.imag
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    colors = np.arange(len(x))
    lc = LineCollection(segments, cmap='viridis', norm=plt.Normalize(0, len(x)))
    lc.set_array(colors)
    lc.set_linewidth(1.5)
    line = ax.add_collection(lc)
    ax.plot(x[0], y[0], 'go', markersize=10, label='Start (z=0)', zorder=3)
    ax.plot(x[-1], y[-1], 'ro', markersize=10, label=f'End (t={T_total})', zorder=3)
    cbar = plt.colorbar(line, ax=ax)
    cbar.set_label('Time Step Index')
    ax.set_title(f'Adaptive reconstructed SLE with κ={kappa}, Final Points={len(z_recons)}', fontsize=16)
    ax.set_xlabel('Real Axis', fontsize=12)
    ax.set_ylabel('Imaginary Axis', fontsize=12)
    ax.legend()
    ax.axis('equal')
    ax.grid(True)
    ax.autoscale_view()
    output = f'curve_reconstructed_points{len(z_recons)}.png'
    png_path = os.path.join(out_dir, output)
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved as {output}")
