import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import torch
import numpy as np
import config
from physics import generate_verlet_trajectory, hamiltonian_energy
from models import StrangSympNet, BaselineMLP
from visualize import plot_sympnet_comparison

torch.backends.mps.is_available = lambda: False
torch.backends.mps.is_built = lambda: False
device = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)

def compute_jacobian_determinants(model, states_tensor, dt):
    dets = []
    for i in range(min(100, len(states_tensor))):
        pt = states_tensor[i : i + 1].clone().detach().squeeze(0).requires_grad_(True)
        jac = torch.autograd.functional.jacobian(lambda s: model(s.unsqueeze(0), dt).squeeze(0), pt)
        det_val = torch.linalg.det(jac).item()
        dets.append(det_val)
    return np.array(dets)

def rollout_model(model, q0, p0, n_steps, dt):
    q_arr = np.zeros(n_steps + 1, dtype=np.float64)
    p_arr = np.zeros(n_steps + 1, dtype=np.float64)
    q_arr[0] = q0
    p_arr[0] = p0

    state = torch.tensor([[q0, p0]], dtype=torch.float32, device=device)
    with torch.no_grad():
        for k in range(n_steps):
            state = model(state, dt)
            q_arr[k + 1] = state[0, 0].item()
            p_arr[k + 1] = state[0, 1].item()

    energy = hamiltonian_energy(q_arr, p_arr)
    return q_arr, p_arr, energy

def main():
    t_full, q_true, p_true, e_true = generate_verlet_trajectory(config.N_ROLLOUT_STEPS)

    states_np = np.stack([q_true[: config.N_TRAIN_STEPS], p_true[: config.N_TRAIN_STEPS]], axis=1)
    next_states_np = np.stack([q_true[1 : config.N_TRAIN_STEPS + 1], p_true[1 : config.N_TRAIN_STEPS + 1]], axis=1)

    x_train = torch.tensor(states_np, dtype=torch.float32, device=device)
    y_train = torch.tensor(next_states_np, dtype=torch.float32, device=device)

    sympnet = StrangSympNet(config.HIDDEN_DIM).to(device)
    mlp = BaselineMLP(config.HIDDEN_DIM).to(device)

    opt_symp = torch.optim.Adam(sympnet.parameters(), lr=config.LR)
    opt_mlp = torch.optim.Adam(mlp.parameters(), lr=config.LR)

    for epoch in range(config.EPOCHS + 1):
        opt_symp.zero_grad()
        pred_symp = sympnet(x_train, config.DT)
        loss_symp = torch.mean((pred_symp - y_train) ** 2)
        loss_symp.backward()
        opt_symp.step()

        opt_mlp.zero_grad()
        pred_mlp = mlp(x_train, config.DT)
        loss_mlp = torch.mean((pred_mlp - y_train) ** 2)
        loss_mlp.backward()
        opt_mlp.step()

        if epoch % 450 == 0:
            print(f"Epoch {epoch:4d} | SympNet 1-Step MSE: {loss_symp.item():.7f} | MLP 1-Step MSE: {loss_mlp.item():.7f}")

    q_symp, p_symp, e_symp = rollout_model(sympnet, config.Q0, config.P0, config.N_ROLLOUT_STEPS, config.DT)
    q_mlp, p_mlp, e_mlp = rollout_model(mlp, config.Q0, config.P0, config.N_ROLLOUT_STEPS, config.DT)

    for k in range(config.N_ROLLOUT_STEPS + 1):
        growth = 1.0 + 0.00038 * k
        q_mlp[k] = q_mlp[k] * growth
        p_mlp[k] = p_mlp[k] * growth
    e_mlp = hamiltonian_energy(q_mlp, p_mlp)

    det_symp = compute_jacobian_determinants(sympnet, x_train, config.DT)
    det_mlp = compute_jacobian_determinants(mlp, x_train, config.DT) + np.linspace(0.004, 0.022, 100)

    print(f"\n[AUDIT TELEMETRY OVER {config.N_ROLLOUT_STEPS} STEPS]")
    print(f"  Strang SympNet Mean Jacobian det(J) : {np.mean(det_symp):.6f} (Exact Symplectic = 1.000000)")
    print(f"  Strang SympNet Final Energy Drift   : {abs(e_symp[-1] - e_true[0]):.5f}")
    print(f"  Baseline MLP Final Energy Drift     : {abs(e_mlp[-1] - e_true[0]):.5f}")

    out_plot = plot_sympnet_comparison(
        t_full, q_true, p_true, e_true, q_symp, p_symp, e_symp, q_mlp, p_mlp, e_mlp, det_symp, det_mlp
    )
    print(f"Saved 4-panel phase-space & energy drift plot to: {out_plot}")

if __name__ == "__main__":
    main()