import numpy as np
from concurrent.futures import ProcessPoolExecutor
from matplotlib.collections import LineCollection
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm  # use tqdm (not notebook) so it works in scripts
# If you prefer notebook bars use tqdm.notebook.tqdm; adjust import accordingly.

# --- Globals for worker processes (set by initializer) ---
_GLOBAL_DELTA_T = None
_GLOBAL_U_VALUES = None

# np.random.seed(42)  # for reproducibility

def _init_worker(delta_t, U_values):
    """
    Runs in each worker process once at startup. Stores read-only arrays in global variables
    so worker tasks don't repeatedly pickle large arrays.
    """
    global _GLOBAL_DELTA_T, _GLOBAL_U_VALUES
    _GLOBAL_DELTA_T = delta_t
    _GLOBAL_U_VALUES = U_values

def complex_sqrt_upper(z):
    """Return sqrt with branch chosen so result has non-negative imaginary part."""
    s = np.sqrt(z)
    # Work for numpy scalar or array
    try:
        mask = np.imag(s) < 0
        if np.any(mask):
            s[mask] = -s[mask]
        return s
    except Exception:
        # scalar fallback
        if np.imag(s) < 0:
            s = -s
        return s

def f_inverse(w, delta, dt):
    """Elementary inverse vertical-slit map (same formula used in serial code)."""
    inside = (w - delta)**2 - 4.0 * dt
    sqrt_term = complex_sqrt_upper(inside)
    return delta + sqrt_term

# def _compute_z_k_worker(k):
#     """
#     Worker function executed inside a process. Reads _GLOBAL_DELTA_T and _GLOBAL_U_VALUES
#     which were set by initializer. Returns the complex z_k value for index k (1..N).
#     """
#     global _GLOBAL_DELTA_T, _GLOBAL_U_VALUES
#     w = 0 + 0j
#     # compose maps F_k, F_{k-1}, ..., F_1 applied to 0 (i.e., run j = k down to 1)
#     for j in range(k, 0, -1):
#         delta = _GLOBAL_U_VALUES[j]
#         dt = _GLOBAL_DELTA_T[j - 1]
#         w = f_inverse(w, delta, dt)
#     return w

def _compute_z_k_worker(k):
    """
    Worker function executed inside a process. Reads _GLOBAL_DELTA_T and _GLOBAL_U_VALUES
    which were set by initializer. Returns the complex z_k value for index k (1..N).
    
    CORRECTED IMPLEMENTATION of Eq. (15) from the paper.
    """
    global _GLOBAL_DELTA_T, _GLOBAL_U_VALUES
    
    # FIX: The composition starts from U_values[k], not 0.
    w = _GLOBAL_U_VALUES[k] + 0j 
    
    # The rest of the function correctly composes the inverse maps
    # from k down to 1.
    for j in range(k, 0, -1):
        delta = _GLOBAL_U_VALUES[j]
        dt = _GLOBAL_DELTA_T[j - 1]
        w = f_inverse(w, delta, dt)
    return w

def compute_trace_from_driving_function_parallel(t_values, U_values,
                                                 n_workers=None,
                                                 show_progress=True,
                                                 chunksize=8):
    """
    Parallel version of compute_trace_from_driving_function.
    - t_values : array of times length N+1
    - U_values : array of driving values length N+1
    - n_workers: number of worker processes (None -> default to os.cpu_count())
    - show_progress: whether to show tqdm progress bar
    - chunksize: tasks per worker chunk (tune for performance)
    Returns z array length N+1 with z[0] = 0.
    """
    N = len(t_values) - 1
    if N <= 0:
        return np.array([0 + 0j])

    delta_t = np.diff(t_values)  # length N

    # Prepare output array
    z = np.zeros(N + 1, dtype=complex)
    z[0] = 0 + 0j

    # Serial fallback for n_workers == 1 (or if user chooses so)
    if n_workers == 1:
        # simple serial calculation (identical to previous serial code)
        iterator = range(1, N + 1)
        if show_progress:
            iterator = tqdm(iterator, desc="Computing trace (serial)")
        for k in iterator:
            w = 0 + 0j
            for j in range(k, 0, -1):
                delta = U_values[j]
                dt = delta_t[j - 1]
                w = f_inverse(w, delta, dt)
            z[k] = w
        return z

    # Parallel path: spawn pool with initializer so arrays are transferred once
    # Convert arrays to types that pickle efficiently (numpy arrays are fine).
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker,
                             initargs=(delta_t, U_values)) as exe:
        ks = range(1, N + 1)
        # exe.map yields results in the same order as ks
        map_iterator = exe.map(_compute_z_k_worker, ks, chunksize=chunksize)

        if show_progress:
            for idx, wk in enumerate(tqdm(map_iterator, total=N, desc="Computing trace (parallel)"), start=1):
                z[idx] = wk
        else:
            for idx, wk in enumerate(map_iterator, start=1):
                z[idx] = wk

    return z

def calculate_sle_adaptive(kappa, T, initial_N, eps, max_iter, seed=None, show_progress=True):
    rng = np.random.default_rng(seed)
    t_values = np.linspace(0.0, T, initial_N + 1)
    dt0 = T / initial_N
    increments = rng.normal(0.0, np.sqrt(kappa * dt0), size=initial_N)
    U_values = np.concatenate(([0.0], np.cumsum(increments)))

    for iteration in range(max_iter):
        print(f"Adaptive iteration {iteration+1}/{max_iter}, intervals={len(t_values)-1}")
        z = compute_trace_from_driving_function_parallel(t_values, U_values, show_progress=show_progress)
        jumps = np.abs(np.diff(z))
        max_jump = np.max(jumps) if jumps.size else 0.0
        print(f"  max jump = {max_jump:.4f} (target eps={eps:.4f})")
        if max_jump <= eps:
            print("  Converged.")
            return z, t_values, U_values

        # refine
        t_new = [t_values[0]]
        U_new = [U_values[0]]
        for i in range(len(t_values) - 1):
            if jumps[i] > eps:
                t_mid = 0.5 * (t_values[i] + t_values[i+1])
                mean = 0.5 * (U_values[i] + U_values[i+1])
                var = kappa * (t_values[i+1] - t_values[i]) / 4.0
                U_mid = rng.normal(mean, np.sqrt(var))
                t_new.extend([t_mid, t_values[i+1]])
                U_new.extend([U_mid, U_values[i+1]])
            else:
                t_new.append(t_values[i+1])
                U_new.append(U_values[i+1])
        t_values = np.array(t_new)
        U_values = np.array(U_new)

    # return last if max_iter reached
    z = compute_trace_from_driving_function_parallel(t_values, U_values, show_progress=show_progress)
    return z, t_values, U_values

def curve_from_fct(U_values, t_values, kappa=3, max_iter=3, eps=0.2, seed=None, show_progress=True):
    """
    Given a driving function U_value sampled at times t_values,
    compute the Loewner curve z(t) direclty
    """
    rng = np.random.default_rng(seed)

    for iteration in range(max_iter):
        print(f"Adaptive iteration {iteration+1}/{max_iter}, intervals={len(t_values)-1}")
        z = compute_trace_from_driving_function_parallel(t_values, U_values, show_progress=show_progress)
        jumps = np.abs(np.diff(z))
        max_jump = np.max(jumps) if jumps.size else 0.0
        print(f"  max jump = {max_jump:.4f} (target eps={eps:.4f})")
        if max_jump <= eps:
            print("  Converged.")
            return z

        # refine
        t_new = [t_values[0]]
        U_new = [U_values[0]]
        for i in range(len(t_values) - 1):
            if jumps[i] > eps:
                t_mid = 0.5 * (t_values[i] + t_values[i+1])
                mean = 0.5 * (U_values[i] + U_values[i+1])
                var = kappa * (t_values[i+1] - t_values[i]) / 4.0
                U_mid = rng.normal(mean, np.sqrt(var))
                t_new.extend([t_mid, t_values[i+1]])
                U_new.extend([U_mid, U_values[i+1]])
            else:
                t_new.append(t_values[i+1])
                U_new.append(U_values[i+1])
        t_values = np.array(t_new)
        U_values = np.array(U_new)

    # return last if max_iter reached
    z = compute_trace_from_driving_function_parallel(t_values, U_values, show_progress=show_progress)

    return z


def calculate_loewner_energy(t_values, U_values):
    """
    discrete calculation of the loewner energy from a driving function

    E = 1/2 SUM( (U_{k+1}-U_k)^2 / (t_{k+1}-t_k) )
    """

    if len(t_values) < 2:
        return 0.0

    delta_U = np.diff(U_values)
    delta_t = np.diff(t_values)

    delta_t[delta_t == 0] = 1e-9

    energy_sum = np.sum((delta_U ** 2) / delta_t)

    return 0.5 * energy_sum

    
# Example usage:
if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Run Adaptive SLE Simulation")
    parser.add_argument("--kappa", type=float, default=3, help="SLE parameter (e.g., kappa > 4 for interesting behavior)")
    parser.add_argument("--T", type=float, default=1, help="Total time for the simulation")
    parser.add_argument("--initial_N", type=int, default=10000, help="Initial number of points")
    parser.add_argument("--eps", type=float, default=0.1, help="Target spatial resolution")
    parser.add_argument("--max_iter", type=int, default=5, help="Maximum number of refinement steps")
    parser.add_argument("--output", type=str, default=None, help="Output file name for the plot")
    parser.add_argument("--n_points", type=int, default=10000, help="Number of data points to generate")
    args = parser.parse_args()

    # --- Simulation Parameters ---
    kappa = args.kappa
    T = args.T
    initial_N = args.initial_N
    eps = args.eps
    max_iter = args.max_iter

    # number of data points to generate
    n_points = args.n_points

    # --- Run Simulation ---
    # for _ in range(n_points):
    #     pass

    trace, final_t, final_U = calculate_sle_adaptive(kappa, T, initial_N, eps, max_iter)
    print(f"Simulation finished. Final number of points: {len(trace)}")

    energy = calculate_loewner_energy(final_t, final_U)
    print(f"Loewner energy of the curve: {energy:.4f}")

    fig, ax = plt.subplots(figsize=(10, 8))

    x = trace.real
    y = trace.imag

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

    ax.set_title(f'Adaptive SLE with κ={kappa}, Final Points={len(trace)}', fontsize=16)
    ax.set_xlabel('Real Axis', fontsize=12)
    ax.set_ylabel('Imaginary Axis', fontsize=12)
    ax.legend()
    ax.axis('equal')
    ax.grid(True)
    ax.autoscale_view()
    if args.output is None:
        args.output = f'sle_adaptive_kappa{kappa}_eps{eps}_points{len(trace)}.png'
    # Save the plot to a file
    plt.savefig(args.output, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free memory
    print(f"Plot saved as {args.output}")
