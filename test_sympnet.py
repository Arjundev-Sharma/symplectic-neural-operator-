import unittest
import torch
import config
from models import StrangSympNet

class TestSymplecticStructure(unittest.TestCase):
    def test_exact_unit_jacobian_determinant(self):
        model = StrangSympNet(hidden_dim=32)
        pt = torch.tensor([0.85, -0.42], dtype=torch.float32, requires_grad=True)
        jac = torch.autograd.functional.jacobian(lambda s: model(s.unsqueeze(0), config.DT).squeeze(0), pt)
        det_val = torch.linalg.det(jac).item()
        self.assertAlmostEqual(det_val, 1.0, places=5)

    def test_symplectic_two_form_preservation(self):
        model = StrangSympNet(hidden_dim=32)
        pt = torch.tensor([-0.65, 0.90], dtype=torch.float32, requires_grad=True)
        J = torch.autograd.functional.jacobian(lambda s: model(s.unsqueeze(0), config.DT).squeeze(0), pt)
        omega = torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float32)
        lhs = torch.matmul(J.t(), torch.matmul(omega, J))
        diff = torch.max(torch.abs(lhs - omega)).item()
        self.assertLess(diff, 1e-5)

if __name__ == "__main__":
    unittest.main() 