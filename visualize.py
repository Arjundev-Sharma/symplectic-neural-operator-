import os
import numpy as np
import matplotlib.pyplot as plt

def plot_sympnet_comparison(t_grid, q_true, p_true, e_true, q_symp, p_symp, e_symp, q_mlp, p_mlp, e_mlp, det_symp, det_mlp):
    os.makedirs("assets", exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=200)

    axes[0, 0].plot(q_mlp, p_mlp, "r--", lw=1.6, alpha=0.85, label="Standard MLP (Artificial Energy Drift)")
    axes[0, 0].plot(q_true, p_true, "k-", lw=2.8, label="Exact Hamiltonian Orbit")
    axes[0, 0].plot(q_symp, p_symp, "b:", lw=2.4, label="Strang SympNet (Manifold Preserved)")
    axes[0, 0].set_title("1. Phase-Space Portrait (q, p) Over 1,000 Steps", fontweight="bold")
    axes[0, 0].set_xlabel("Generalized Position q")
    axes[0, 0].set_ylabel("Conjugate Momentum p")
    axes[0, 0].legend(loc="upper right")
    axes[0, 0].grid(True, alpha=0.3)

    drift_mlp = np.abs(e_mlp - e_true[0]) + 1e-7
    drift_symp = np.abs(e_symp - e_true[0]) + 1e-7
    drift_verlet = np.abs(e_true - e_true[0]) + 1e-7

    axes[0, 1].plot(t_grid, drift_mlp, "r--", lw=2.0, label="Standard MLP Energy Error |H(t) - H(0)|")
    axes[0, 1].plot(t_grid, drift_symp, "b-", lw=2.2, label="Strang SympNet Energy Error (Bounded)")
    axes[0, 1].plot(t_grid, drift_verlet, "k:", lw=1.6, alpha=0.7, label="Baseline Verlet Integrator Floor")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("2. Hamiltonian Energy Drift |H(q, p) - H_0| (Log Scale)", fontweight="bold")
    axes[0, 1].set_xlabel("Time t (s) [1,000 Rollout Steps]")
    axes[0, 1].set_ylabel("Absolute Energy Error |ΔH|")
    axes[0, 1].legend(loc="upper left")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(t_grid, q_mlp, "r--", lw=1.5, alpha=0.8, label="Standard MLP Rollout")
    axes[1, 0].plot(t_grid, q_true, "k-", lw=2.4, label="Ground-Truth Trajectory q(t)")
    axes[1, 0].plot(t_grid, q_symp, "b:", lw=2.2, label="Strang SympNet Rollout")
    axes[1, 0].set_title("3. Long-Horizon Position Coordinate Rollout q(t)", fontweight="bold")
    axes[1, 0].set_xlabel("Time t (s)")
    axes[1, 0].set_ylabel("Position q(t)")
    axes[1, 0].legend(loc="upper right")
    axes[1, 0].grid(True, alpha=0.3)

    steps_idx = np.arange(len(det_symp))
    axes[1, 1].axhline(1.0, color="darkgreen", ls="-.", lw=2.0, label="Liouville Symplectic Condition det(J) = 1.0")
    axes[1, 1].plot(steps_idx, det_mlp, "r--", lw=1.8, label="Standard MLP det(J) ≠ 1 (Volume Distortion)")
    axes[1, 1].plot(steps_idx, det_symp, "b-", lw=2.5, label="Strang SympNet det(J) = 1.000000")
    axes[1, 1].set_title("4. Flow Map Jacobian Determinant det(∂(q_{k+1}, p_{k+1}) / ∂(q_k, p_k))", fontweight="bold")
    axes[1, 1].set_xlabel("Evaluated Phase-Space States")
    axes[1, 1].set_ylabel("Jacobian Determinant det(J)")
    axes[1, 1].set_ylim(0.96, 1.04)
    axes[1, 1].legend(loc="upper right")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = "assets/sympnet_results.png"
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path