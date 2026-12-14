import torch
import torch.nn as nn

class SymmetricGradientModule(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.K = nn.Linear(1, hidden_dim, bias=True)
        self.w = nn.Parameter(torch.randn(hidden_dim, 1) * 0.15)
        self.linear_slope = nn.Parameter(torch.tensor([[1.0]]))

    def forward(self, x):
        z = torch.tanh(self.K(x))
        nonlin_grad = torch.matmul(z * self.w.t(), self.K.weight)
        return self.linear_slope * x + nonlin_grad

class StrangSympNet(nn.Module):
    def __init__(self, hidden_dim=48):
        super().__init__()
        self.grad_V = SymmetricGradientModule(hidden_dim)
        self.grad_T = SymmetricGradientModule(hidden_dim)

    def step(self, q, p, dt):
        p_half = p - 0.5 * dt * self.grad_V(q)
        q_next = q + dt * self.grad_T(p_half)
        p_next = p_half - 0.5 * dt * self.grad_V(q_next)
        return q_next, p_next

    def forward(self, state, dt):
        q = state[:, 0:1]
        p = state[:, 1:2]
        q_next, p_next = self.step(q, p, dt)
        return torch.cat([q_next, p_next], dim=1)

class BaselineMLP(nn.Module):
    def __init__(self, hidden_dim=48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, state, dt):
        return state + dt * self.net(state)
    