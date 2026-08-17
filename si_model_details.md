# Supplementary Information: Model Details

## (i) Neural Network Architecture
The framework employs three separate Multi-Layer Perceptrons (MLPs) to predict the deposition rate parameter ($D_{\rho}$), the grain growth rate parameter ($k_g$), and the Surface Area/Volume Ratio correction factor (SIF), respectively. 

* **Structure**: Each MLP utilizes residual connections and Layer Normalization. Specifically, the network consists of an initial linear projection followed by a series of residual blocks (`lblock`). Each residual block contains two linear transformations separated by an activation function, culminating in a LayerNorm and a skip connection.
* **Hidden Widths**: 
  * $D_{\rho}$ and $k_g$ Networks: 3 input features $\rightarrow$ hidden sizes of `[64, 8]` $\rightarrow$ 1 output.
  * SIF Network: 2 input features $\rightarrow$ hidden sizes of `[16, 8]` $\rightarrow$ 1 output.
* **Activations**: 
  * **Hidden Layers**: Exponential Linear Unit (ELU) activation is used across all hidden layers.
  * **Output Layers**: 
    * For $D_{\rho}$ and $k_g$, the output is passed through a shifted Softplus function: $\text{Softplus}(y + 0.5413)$, which then multiplies the analytical baseline.
    * For the SIF correction, the output uses a bounded Tanh function to tightly constrain the modifier between 0.9 and 1.1: $\text{SIF}_{\text{pred}} = \text{SIF}_{\text{analytical}} \times (1.0 + 0.1 \times \text{Tanh}(y))$.

## (ii) Neural Network Inputs and Normalization
Contrary to the initial assumption that all NNs share $(T, \rho, G)$ as inputs, the architecture employs specialized features tailored for each network's physical objective:

* **$D_{\rho}$ and $k_g$ Networks**: The inputs are based on thermal conditions and the analytical kinetic parameter baselines.
  1. **Temperature ($T$)**: Linear normalization by $1000$ K $\rightarrow T / 1000$.
  2. **Temperature Ramp Rate ($T_r$)**: Logarithmic normalization using a baseline of 50 K/hr $\rightarrow \log_{10}(T_r / 50)$.
  3. **Analytical Baseline Parameter**: Logarithmic scaling of the base parameter $\rightarrow \log_{10}(\max(D_{\text{eff}}, 10^{-50}))$ for the $D_{\rho}$ model, and $\log_{10}(\max(k_g, 10^{-50}))$ for the $k_g$ model.
* **SIF Network**: The inputs represent the current structural state.
  1. **Analytical SIF ($s$)**: Fed directly without additional scaling.
  2. **Density ($\rho$)**: Linearly normalized by $1.0$ kg/m$^3$ $\rightarrow \rho / 1.0$.
  *(Note: Grain size $G$ is extracted and normalized by $10^{-7}$ in the code, but it is ultimately excluded from the final concatenated input tensor `x` passed to the NN.)*

## (iii) Loss Function
The model is optimized using a normalized Mean Squared Error (MSE) computed over both density ($\rho$) and grain size ($G$) transient experimental measurements:
$$ \mathcal{L}_{\text{MSE}} = \frac{\sum ( \rho_{\text{exp}} - \rho_{\text{pred}} )^2}{\sum \rho_{\text{exp}}^2} + \frac{\sum ( G_{\text{exp}} - G_{\text{pred}} )^2}{\sum G_{\text{exp}}^2} $$
In addition to the primary observables, the total loss function incorporates:
* An $L_2$ regularization penalty on all NN weights ($\lambda = 10^{-7}$).
* A Poisson solver error penalty term ($\lambda = 10^{-2}$) to ensure physical and numerical consistency.

## (iv) Deep-Ensemble Protocol
* **Number of Members**: An ensemble size of **5** independent models is used.
* **Randomization Strategy**: The ensemble members are differentiated through training-seed randomization. A master PRNG key (e.g., `seed = 600`) is sequentially split into independent subkeys. These subkeys deterministically, yet independently, initialize the distinct network weights for each of the 5 members.

## (v) Optimizer and Training Hyperparameters
* **Optimizer**: `optax.adam` (Adaptive Moment Estimation) is used for updating NN weights. (Physical parameter baselines are updated via standard SGD).
* **Learning Rate**: 
  * The NNs utilize a Cosine Decay schedule. The learning rate begins at **$0.01$** ($10^{-2}$) and decays smoothly to a minimum defined by $\alpha=0.1$ ($10^{-3}$) over the course of training.
* **Batch Construction**: Full-batch training is executed over all valid experimental scenarios (`case_list`) simultaneously per step.
* **Epochs**: Models are trained for **1000** epochs.

## (vi) Autoregressive Integrator Scheme
* **Time-Stepping Scheme**: A **Forward Euler** scheme is used to advance the states in time (e.g., $\rho_{t+\Delta t} = \rho_t + \Delta t \cdot \dot{\rho}$). 
* **Integration Step ($\Delta t$)**: The simulation leverages a constant macroscopic time-step of $\Delta t = \textbf{36,000}$ seconds (10 hours) as defined in the default configuration.
