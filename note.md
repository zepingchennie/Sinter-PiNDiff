(i) NN Architecture
-------------------
Three separate neural networks are used, all built with dm-haiku (hk.Module):

  - k_g NN (grain-growth rate correction):  layers = [3, 64, 8, 1]
  - D_rho NN (densification diffusivity correction): layers = [3, 64, 8, 1]
  - SIF NN (stress intensity factor correction): layers = [2, 16, 8, 1]

Layer notation: [input_dim, hidden_1, hidden_2, output_dim].

Architecture pattern (shared by all three via the MLP class):
  - First layer: hk.Linear projection to hidden_1 width.
  - Each subsequent hidden layer is a residual block (lblock):
      Linear(hidden) → activation → Linear(hidden), then LayerNorm, plus skip connection:
      output = LayerNorm(net(x)) + x
    followed by the activation again, then a Linear to the next width.
  - Final output layer: initialized with all-zero weights and biases
    (w_init=Constant(0.0), b_init=Constant(0.0)), so the NN starts as a
    zero-correction at initialization.
  - Hidden activation: ELU (for all three NNs).
  - Output activation: None (no activation at the MLP output).

Output post-processing (applied after the MLP):
  - k_g and D_rho: softplus(y + 0.5413) * analytical_value
    The shift +0.5413 makes softplus(0.5413) ≈ 1.0, so at initialization
    (y=0 due to zero-init final layer) the multiplicative correction is ≈ 1×
    the analytical value.
  - SIF: SIF_analytical * (1.0 + 0.1 * tanh(y))
    Bounds the NN correction to ±10% of the analytical SIF.


(ii) NN Inputs and Normalization
--------------------------------
k_g NN — 3 inputs:
  1. T / T_order                          (Temperature / 1000)
  2. log10(ramp_rate / ramp_order)        (log10 of heating rate / 50)
  3. log10(max(k_G_analytical, 1e-50))    (log10 of analytical grain-growth coeff)

D_rho NN — 3 inputs:
  1. T / T_order                          (Temperature / 1000)
  2. log10(ramp_rate / ramp_order)        (log10 of heating rate / 50)
  3. log10(max(D_eff_analytical, 1e-50))  (log10 of analytical diffusivity)

SIF NN — 2 inputs:
  1. SIF_analytical                       (= sqrt(1 - rho))
  2. density / density_order              (relative density / 1.0)

Normalization constants (for the ND / ThO2 case):
  T_order       = 1e3       (K)
  density_order = 1e0       (fractional density)
  grain_order   = 1e-7      (m)
  ramp_order    = 50.0      (°C/s or K/s)
  Por_order     = 1e-1

Note: density and grain size variables are prepared in each NN's apply()
method but are not always concatenated into the input vector. For k_g and
D_rho, only (T, ramp_rate, analytical_coefficient) are used. For SIF,
only (SIF_analytical, density) are used.


(iii) Loss Function
-------------------
Total loss = err_total + L2_reg

  err_total = err_rho + err_grain   (equal weight, no explicit weighting)

  err_rho   = sum over cases of:  mean((rho_exp - rho_pred)^2) / mean(rho_exp^2)
  err_grain = sum over cases of:  mean((G_exp   - G_pred  )^2) / mean(G_exp^2)
              (only for cases that have grain measurements)

  L2_reg    = 1e-7 * sum over all NN weight leaves of mean(w^2)

  E_sol_err = 1e-2 * mean(sqrt(Poisson_solver_residual))
              (added to final loss as well)

Temporal interpolation: simulation outputs are linearly interpolated to
experimental measurement times using precomputed weights (w1, w2).

The loss is normalized MSE (divided by mean(x_exp^2)), applied separately
to density and grain, then summed with equal weight.


(iv) Deep Ensemble Protocol
----------------------------
  - Number of ensemble members: 5
  - Master random seed: 600 (jax.random.PRNGKey(600))
  - Seed randomization: for each of the 5 members, a new subkey is generated
    via jax.random.split(key). Each member gets a different random initialization
    of all NN parameters. Physical parameters (D0, Q, k0, etc.) are identically
    initialized across all members.
  - Training: all 5 members are trained simultaneously via jax.vmap over the
    parameter/optimizer-state axis. All members see the same data (full-batch)
    at every epoch; only weight initialization differs.
  - Shaded bands in figures: ±3σ (mean ± 3 × standard deviation) across the
    5 ensemble members (std_ord = 3 in post_pred.py). Computed as:
      mu  = jnp.mean(x, axis=0)   (mean over ensemble axis)
      std = jnp.std(x, axis=0)    (std over ensemble axis)
      band = [mu - 3*std, mu + 3*std]


(v) Optimizer, Learning Rate, Batch Construction, Epochs
---------------------------------------------------------
NN parameters:
  - Optimizer: Adam (optax.adam, eps=1e-30)
  - Learning rate: cosine decay from 1e-2 to 1e-5
    (optax.cosine_decay_schedule(1e-2, decay_steps=nepoch, alpha=1e-3))
  - If train_ord > 0, a warmup phase at lr=1e-10 precedes the cosine schedule.
    Default train_ord = 0 (no warmup).

Physical parameters:
  - Optimizer: SGD (optax.sgd)
  - Learning rate: cosine decay from 0.01, alpha=0.1 over nepoch steps.

Aleatoric UQ parameter:
  - Optimizer: SGD (optax.sgd)
  - Learning rate: cosine one-cycle schedule, peak=0.01, pct_start=0.50,
    div_factor=100, final_div_factor=100.

Gradient clipping: UQ gradients are element-wise clipped to [-0.1, 0.1].

Batch construction: full-batch training. All experimental cases are loaded
at once and used in every epoch. No mini-batching or shuffling.

Epochs: 1000 (nepoch = 1000).

Model checkpointing: every 100 epochs.


(vi) Autoregressive Integrator
-------------------------------
  - Time-stepping scheme: Forward Euler (explicit)
      density(t+dt) = density(t) + dt * drho/dt
      grain(t+dt)   = grain(t)   + dt * dG/dt
      T(t+dt)       = min(T(t) + dt * ramp_rate, T_hold)

  - Time step: dt = 1 second

  - Total simulation time: 330 seconds (nSec = [330]) → 330 time steps

  - Implementation: jax.lax.scan with jax.checkpoint for memory-efficient
    backpropagation through the full unrolled trajectory (adjoint method /
    differentiable ODE solve).

  - Densification ODE: drho/dt = C0 * D_rho * SIF / (G^m * R * T)
      where m = 3 (lattice diffusion exponent), C0 = V_m (molar volume of ThO2)

  - Grain growth ODE: dG/dt = k_g / G^p
      where p = 2 (surface diffusion exponent)

  - Analytical k_g includes pore-pinning (Zener): k_G = k0 * exp(-Q_G/(R*T)) * rho^3

  - Analytical D_rho: D_rho = D0 * exp(-Q_rho/(R*T))

  - Analytical SIF: sqrt(1 - rho)


Additional Reproducibility Details
------------------------------------
  - Framework: JAX + dm-haiku + optax
  - Precision: float64 (jax_enable_x64 = True)
  - Spatial grid (ND case): 2D axisymmetric cylindrical, 2×2 nodes (r × z),
    domain r ∈ [0, 0.0031] m, z ∈ [0, 0.00042] m — effectively a 0-D lumped
    model (homogeneous in space).
  - Initial grain size: G0 = 5 nm
  - Material: ThO2, M_ThO2 = 0.26404 kg/mol, rho_ThO2 = 9700 kg/m^3
  - Physical constants: R = 8.314 J/mol/K, kB = 1.38e-23 J/K
  - Initial physical parameter values (ND case):
      k0     = 6.547 × 10^(-15)   (m^3/s, from k_coeff * 10^k_order)
      Q_G    = 2.26657 × 10^5     (J/mol, from Q_G_coeff * 10^Q_G_order)
      D0     = 1.3407 × 10^(-5)   (m^2/s, from D0_coeff * 10^D0_order)
      Q_rho  = 2.98919 × 10^5     (J/mol, from Q_rho_coeff * 10^Q_rho_order)
