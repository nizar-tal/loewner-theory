import numpy as np
import os
import matplotlib
matplotlib.use('Agg')   # headless-safe backend
import matplotlib.pyplot as plt
from tqdm import tqdm
from matplotlib.collections import LineCollection

from curve import calculate_sle_adaptive, curve_from_fct

# ---------- utilities ----------
def complex_sqrt_upper(z):
    """Return sqrt with branch chosen so result has non-negative imaginary part.
       Works for numpy arrays or scalars."""
    s = np.sqrt(z)
    # vectorized handling
    try:
        mask = np.imag(s) < 0
        if np.any(mask):
            s[mask] = -s[mask]
        return s
    except Exception:
        if np.imag(s) < 0:
            return -s
        return s

def make_h_map_from_wk(wk):
    """
    Given wk (complex) produce (delta, Delta, h_map) where
    h_map(z) = sqrt((z - delta)^2 + 4*Delta) with sqrt branch chosen to
    have non-negative imaginary part.
    """
    delta = float(np.real(wk))
    im = float(np.imag(wk))
    # capacity must be (Im(wk))^2 / 4
    Delta = (im * im) / 4.0
    if Delta < 0:
        Delta = 0.0

    def h_map(z):
        inside = (z - delta) * (z - delta) + 4.0 * Delta
        return complex_sqrt_upper(inside)
    return delta, Delta, h_map

# ---------- explicit inverse: curve -> driving ----------
def curve_to_driving_explicit(Z, enforce_scaling=True, scale_target=1.0, verbose=True):
    """
    Explicit O(N^2) inverse algorithm (no series blocks) that computes
    (T, U) from an array Z of complex points (Z[0] must be 0).

    Args:
        Z : numpy array length N+1 of complex numbers (Z[0] == 0)
        enforce_scaling : if True scale Z so max(|Z|) ~ scale_target to improve numerical stability.
        scale_target : target maximum modulus after scaling (default 1.0)
        verbose : print progress

    Returns:
        (T, U) numpy arrays length N+1 (T[0]=0, U[0]=0)
    """
    Z = np.asarray(Z, dtype=complex)
    if Z.shape[0] < 2:
        return np.array([0.0]), np.array([0.0])
    if Z[0] != 0:
        raise ValueError("Z[0] must be 0+0j")

    # optional scaling to keep numbers ~ O(1)
    if enforce_scaling:
        maxabs = np.max(np.abs(Z))
        if maxabs == 0:
            scale = 1.0
        else:
            scale = maxabs / float(scale_target)
        if scale != 1.0 and scale != 0.0:
            Z = Z / scale
        else:
            scale = 1.0
    else:
        scale = 1.0

    N = len(Z) - 1
    U = np.zeros(N + 1, dtype=float)
    T = np.zeros(N + 1, dtype=float)

    # list of h_map functions (h1, h2, ...)
    h_maps = []
    h_hat_series = []   # optional placeholder if you later want series
    # we will also keep per-step w moduli for possible later block radius calc
    w_modulus_history = []

    if verbose:
        print(f"[explicit inverse] N={N}, scaling factor applied = {scale:.6g}")

    for k in tqdm(range(1, N + 1), desc='Computing driving fct'):
        # compute w_k = h_{k-1} o ... o h_1 ( Z[k] )
        current = Z[k]
        # ignore padding 0
        if abs(current) < 1e-12:
            continue

        # apply h1, h2, ... h_{k-1} in order; these are already stored
        for h in h_maps:
            current = h(current)

        w_k = current
        w_modulus_history.append(abs(w_k))

        # numerical checks: imag part should be non-negative for slit tip
        if np.imag(w_k) <= 0:
            # allow small negative due to rounding but flag large negative
            if np.imag(w_k) < -1e-12:
                # This is suspicious; we still proceed but warn
                if verbose:
                    print(f"Warning: imag(w_k) negative at k={k}, imag={np.imag(w_k)}")
            # clamp tiny negative to zero
            w_k = complex(np.real(w_k), max(np.imag(w_k), 0.0))

        # determine new elementary map h_k from w_k
        delta_k, Delta_k, new_h = make_h_map_from_wk(w_k)

        # append new map
        h_maps.append(new_h)

        # update U and T (remember scaling)
        U[k] = U[k - 1] + delta_k * scale   # U rescales linearly with spatial scale
        T[k] = T[k - 1] + Delta_k * (scale ** 2)   # capacities scale quadratically

    if verbose:
        print("[explicit inverse] done")

    return T, U


if __name__ == '__main__':

    kappa = 3 
    T = 1 
    initial_N = 5000 
    eps = 0.1 
    max_iter = 3 

    Z, t_values, U_values = calculate_sle_adaptive(kappa, T, initial_N, eps, max_iter, seed=None, show_progress=True)
    # after you compute Z, t_values, U_values
    # choose a reduced subsample if N large (explicit O(N^2) cost).
    max_points_for_explicit = 1000
    N_total = len(Z) - 1
    if N_total > max_points_for_explicit:
        # uniform subsample indices but keep first and last
        idxs = np.linspace(0, N_total, max_points_for_explicit + 1, dtype=int)
        Z_sub = Z[idxs]
        t_sub = t_values[idxs]
        U_sub = U_values[idxs]
    else:
        Z_sub = Z
        t_sub = t_values
        U_sub = U_values

    T_rec, U_rec = curve_to_driving_explicit(Z_sub, enforce_scaling=True, scale_target=1.0, verbose=True)

    # Now compute L2 distance between original and recovered U (align lengths)
    # Note: both are arrays of the same length by construction (subsampled the same)
    diff = U_sub - U_rec
    distance = np.linalg.norm(diff)
    print(f"[TEST] L2 distance between original U and recovered U (subsampled): {distance:.6e}")

    # Save comparison plot
    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "U_recovered_vs_original.png")

    plt.figure(figsize=(8,4))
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


    print("[INFO] generating curves for comparsion...")
    # get the curves of the original U and the approximated U
    z_original = curve_from_fct(U_values, t_values)
    z_recons = curve_from_fct(U_rec, T_rec)

    # save the plots for both separated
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
    ax.plot(x[-1], y[-1], 'ro', markersize=10, label=f'End (t={T})', zorder=3)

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
    # Save the plot to a file
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free memory
    print(f"Plot saved as {output}")


    # save the plots for both separated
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
    ax.plot(x[-1], y[-1], 'ro', markersize=10, label=f'End (t={T})', zorder=3)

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
    # Save the plot to a file
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free memory
    print(f"Plot saved as {output}")

    # --- Conference-style figure: SLE curve and driving function side by side ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={'wspace': 0.25})
    # SLE curve (no title, minimal labels)
    ax_curve = axes[0]
    x = z_original.real
    y = z_original.imag
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    colors = np.arange(len(x))
    lc = LineCollection(segments, cmap='viridis', norm=plt.Normalize(0, len(x)))
    lc.set_array(colors)
    lc.set_linewidth(1.5)
    ax_curve.add_collection(lc)
    ax_curve.plot(x[0], y[0], 'go', markersize=6, zorder=3)
    ax_curve.plot(x[-1], y[-1], 'ro', markersize=6, zorder=3)
    ax_curve.set_xlabel('Re')
    ax_curve.set_ylabel('Im')
    ax_curve.axis('equal')
    ax_curve.grid(True, alpha=0.3)
    ax_curve.autoscale_view()
    # Driving function plot
    ax_drive = axes[1]
    ax_drive.plot(t_values, U_values, color='C0', lw=1.5)
    ax_drive.set_xlabel('t')
    ax_drive.set_ylabel('U(t)')
    ax_drive.grid(True, alpha=0.3)
    # Save conference-style figure
    png_path = os.path.join(out_dir, "conference_sle_curve_and_driving.png")
    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Conference-style figure saved as {png_path}")
