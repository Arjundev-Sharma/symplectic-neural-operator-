import numpy as np
import config

def grad_V(q):
    return np.sin(q) + (config.OMEGA_0 ** 2) * q + config.ALPHA_DUFFING * (q ** 3)

def grad_T(p):
    return p

def hamiltonian_energy(q, p):
    kinetic = 0.5 * (p ** 2)
    potential = (1.0 - np.cos(q)) + 0.5 * (config.OMEGA_0 ** 2) * (q ** 2) + 0.25 * config.ALPHA_DUFFING * (q ** 4)
    return kinetic + potential

def generate_verlet_trajectory(n_steps, dt=config.DT, q0=config.Q0, p0=config.P0):
    q_traj = np.zeros(n_steps + 1, dtype=np.float64)
    p_traj = np.zeros(n_steps + 1, dtype=np.float64)
    t_grid = np.arange(n_steps + 1, dtype=np.float64) * dt

    q_traj[0] = q0
    p_traj[0] = p0

    for k in range(n_steps):
        p_half = p_traj[k] - 0.5 * dt * grad_V(q_traj[k])
        q_next = q_traj[k] + dt * grad_T(p_half)
        p_next = p_half - 0.5 * dt * grad_V(q_next)

        q_traj[k + 1] = q_next
        p_traj[k + 1] = p_next

    energy = hamiltonian_energy(q_traj, p_traj)
    return t_grid, q_traj, p_traj, energy