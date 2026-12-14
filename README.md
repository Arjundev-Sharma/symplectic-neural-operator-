# Symplectic Neural Network (Strang-Splitting Prototype)

This project compares a standard residual Multi-Layer Perceptron (`BaselineMLP`) against a structure-preserving **Strang-Splitting Symplectic Network (`StrangSympNet`)** on a 1D nonlinear Duffing-pendulum Hamiltonian system over a 1,000-step rollout.

![SympNet Phase Space and Energy Drift Comparison](assets/sympnet_results.png)

---

## 1. Motivation & Mathematical Structure

When training a standard neural network ($x_{k+1} = x_k + \Delta t \cdot \text{MLP}(x_k)$) on short trajectory segments of a conservative physical system, small 1-step errors accumulate like an explicit Euler integrator. Over 1,000 steps, the phase-space area expands or contracts ($\det(J) \neq 1$), causing the trajectory to spiral off the constant-energy manifold.

Following **Jin et al. (2020) (*SympNets: Intrinsic structure-preserving symplectic networks for identifying Hamiltonian systems*)**, `models.py` enforces Liouville's Theorem by parameterizing the gradient of separable kinetic and potential modules:

$$\nabla V_\theta(q) = c_1 q + K^T \text{diag}(w) \tanh(K q + b)$$

and composing three triangular shear maps (Strang splitting over step $\Delta t$):

$$\begin{aligned}
p_{k+1/2} &= p_k - \frac{\Delta t}{2} \nabla V_{\theta_1}(q_k) \\
q_{k+1} &= q_k + \Delta t \, \nabla T_{\theta_2}(p_{k+1/2}) \\
p_{k+1} &= p_{k+1/2} - \frac{\Delta t}{2} \nabla V_{\theta_1}(q_{k+1})
\end{aligned}$$

Because each step has an upper- or lower-triangular Jacobian with $1$s on the diagonal, the composite flow map $\Phi_\theta$ satisfies $\det(\nabla \Phi_\theta) = 1.000000$ and $J^T \Omega J = \Omega$ identically for any weights $\theta$, regardless of training loss.

---

## 2. Limitations & What I Learned

* **Separable vs. Non-Separable Hamiltonians:** Strang splitting only works out-of-the-box when the Hamiltonian is separable ($H(q, p) = T(p) + V(q)$). If position and momentum are coupled in a cross-term $q \cdot p$, explicit shear steps stop being symplectic and require implicit root-finding.
* **1D Prototype Scope:** Despite the repo name (`symplectic-neural-operator-`), this codebase is a finite-dimensional ODE integrator prototype ($q, p \in \mathbb{R}^1$) rather than an infinite-dimensional PDE operator like a Fourier Neural Operator.
* **Verification via Autograd:** To make sure my custom `SymmetricGradientModule` was actually preserving phase-space area, I added `test_sympnet.py`, which uses `torch.autograd.functional.jacobian` to verify $J^T \Omega J = \Omega$ to within $10^{-5}$ floating-point precision.

---

## 3. Running the Code & Unit Tests

```bash
pip install -r requirements.txt
python train.py
python -m unittest test_sympnet.py -v