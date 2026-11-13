# SINDy for Stochastic Differential Equations

This repository contains the MATLAB implementation associated with the paper:

**“A MATLAB Code for Discovering Governing Dynamics in Stochastic Differential Equations Using SINDy”**

**Authors:**

- **Dimitri Breda** — Department of Mathematics, Computer Science and Physics, University of Udine; CDLab.
- **Dajana Conte** — Department of Mathematics, University of Salerno.
- **Ida Santaniello** — Department of Mathematics, University of Salerno.
- **Raffaele D'Ambrosio** — Department of Information Engineering, Computer Science and Mathematics, University of L'Aquila.
- **Muhammad Tanveer** — CDLab — University of Udine; Laboratory for Industrial and Applied Mathematics, York University.

The repository provides the MATLAB implementation for the data-driven identification of stochastic differential equations (SDEs) using the Sparse Identification of Nonlinear Dynamics (SINDy) framework.

The implementation includes two numerical approaches and four estimation methods for the identification of drift and diffusion covariance, applied to the Kubo oscillator and the stochastic SIR model.

Two stochastic models are considered:

- **Kubo oscillator**
- **Stochastic SIR model**

Four estimators are implemented for drift and diffusion covariance identification [2,3]:

- **KM** – Kramers–Moyal
- **FD** – Forward Differences
- **CD** – Central Differences
- **TR** – Trapezoidal Rule

The numerical experiments compare two approaches for estimating the drift and diffusion covariance, combined with sparse polynomial regression.

---

## Workflow

The identification procedure consists of the following steps:

1. Generate stochastic trajectories using the Euler–Maruyama method following the routines `eulerMaruyama` and `wiener`[6].
2. Estimate the drift and diffusion covariance using KM, FD, CD, or TR.
3. Identify the sparse coefficients using SINDy.
4. Reconstruct the identified stochastic trajectories.
5. Evaluate the absolute errors of the active coefficients, trajectory RMSE, and computational time.
6. Save the numerical results for subsequent analysis.

### Approach A – Local Realizations [1]

Approach A estimates the drift and diffusion covariance using multiple local realizations generated from the reference states.

The estimated quantities are used as inputs for sparse polynomial regression to identify the governing stochastic dynamics.

### Approach B – Multiple Trajectories [1]

Approach B generates an ensemble of independent stochastic trajectories.

For each reference state, nearby ensemble states are selected using a prescribed neighborhood tolerance. Local drift and diffusion covariance estimates are obtained by averaging over the selected states.

Reference states with fewer than the required number of neighbors are excluded from the regression.

For the CD and TR estimators, instrumental-variable formulations are used as described in the accompanying paper.

---
## Repository Structure

The repository is organized into two main folders:

- **Kubo** – MATLAB implementation for the Kubo oscillator.
- **SIR** – MATLAB implementation for the stochastic SIR model.

Each folder contains the scripts for both identification approaches:

- `main_ApproachA.m` – Local realizations approach.
- `main_ApproachB.m` – Multiple trajectories approach.

To reproduce the numerical experiments, navigate to the folder of the selected model and run the corresponding main script, starting with Approach B.

----

## Execution Order

**Approach B must be run before Approach A.**

Approach B generates and saves the common reference trajectories and the corresponding Wiener increments used for trajectory reconstruction and comparison between the two approaches.

Recommended execution order:

1. Run `main_ApproachB.m` for the selected model.
2. Generate or load the common reference trajectories and Wiener increments.
3. Run `main_ApproachA.m` for the same model.
4. When requested, select the corresponding Approach B output folder.

The same reference trajectories and Wiener increments are used to ensure consistent comparisons between the two approaches.

---

## Approach B – Kubo

### Running the Code

Run:

`main_ApproachB.m`

The script automatically creates the output folder:

`SDE-SINDy-ApproachB-Kubo`

The code automatically:

- Generates or loads the common reference trajectories.
- Generates an ensemble of independent stochastic trajectories.
- Searches for neighboring ensemble states within the prescribed tolerance.
- Estimates drift and diffusion covariance.
- Performs sparse SINDy regression.
- Reconstructs the identified stochastic trajectories.
- Computes coefficient errors, trajectory RMSE, and computational time.
- Stores the numerical results.

The common reference trajectories are saved in folders of the form:

`CommonReference-Kubo-N...-R...`

These files are subsequently used by Approach A.

### Main Parameters

The main script allows the user to modify:

- `methods`
- `M_values`
- `N_values`
- `R_values`
- `tolerance_values`
- `library_configs`
- `lambda`
- `trainRatio`
- `max_iter`
- `minNeighbours`
- `seed_value`
- `useParallel`

To run all four estimators:

```matlab
methods = {'KM', 'FD', 'CD', 'TR'};
```

### Output

A global summary is saved as:

- `summary_ApproachB_Kubo.csv`
- `summary_ApproachB_Kubo.mat`

The summary includes trajectory RMSE, computational time, tolerance, and the fraction of successfully estimated reference states.

The identified coefficients and their errors are stored in the corresponding simulation workspaces.

---

## Approach A – Kubo

### Running the Code

First run Approach B to generate the common reference trajectories.

Then run:

`main_ApproachA.m`

When requested, select the Approach B folder containing the common reference data.

The output folder is automatically created as:

`SDE-SINDy-ApproachA-Kubo`

The code automatically:

- Generates local stochastic realizations.
- Estimates drift and diffusion covariance.
- Performs sparse SINDy regression.
- Reconstructs the identified stochastic trajectories.
- Computes coefficient errors, trajectory RMSE, and computational time.
- Stores the numerical results.

### Main Parameters

The main script allows the user to modify:

- `methods`
- `M_values`
- `N_values`
- `R_values`
- `library_configs`
- `lambda`
- `trainRatio`
- `max_iter`
- `seed_value`

To run all four estimators:

```matlab
methods = {'KM', 'FD', 'CD', 'TR'};
```

### Output

A global summary is saved as:

- `summary_ApproachA_Kubo.csv`
- `summary_ApproachA_Kubo.mat`

The summary includes trajectory RMSE and computational time.

Identified coefficients and coefficient errors are stored in the corresponding simulation workspaces.

---

## Approach B – SIR

### Running the Code

Run:

`main_ApproachB.m`

The script automatically creates the output folder:

`SDE-SINDy-ApproachB-SIR`

The code automatically:

- Generates or loads the common SIR reference trajectories.
- Generates an ensemble of independent stochastic SIR trajectories.
- Identifies neighboring ensemble states using a prescribed tolerance.
- Estimates drift and diffusion covariance.
- Performs sparse SINDy regression.
- Reconstructs the identified stochastic trajectories.
- Computes coefficient errors, trajectory RMSE, and computational time.
- Stores the numerical results.

The SIR diffusion covariance contains the fourth-degree polynomial term \(S^2I^2\). Therefore, diffusion polynomial libraries of degree at least four are used.

### Main Parameters

The main script allows the user to modify:

- `methods`
- `M_values`
- `N_values`
- `R_values`
- `tolerance_values`
- `library_configs`
- `lambda`
- `trainRatio`
- `max_iter`
- `minNeighbours`
- `seed_value`
- `useParallel`

The SIR model parameters are:

- `beta` – Infection rate
- `gamma` – Recovery rate
- `sigma` – Noise intensity

### Output

A global summary is saved as:

- `summary_ApproachB_SIR.csv`
- `summary_ApproachB_SIR.mat`

The summary includes trajectory RMSE, computational time, tolerance, and the fraction of successfully estimated reference states.

Identified coefficients and coefficient errors are stored in the corresponding simulation workspaces.

---

## Approach A – SIR

### Running the Code

First run Approach B for the SIR model to generate the common reference trajectories.

Then run:

`main_ApproachA.m`

When requested, select the Approach B folder containing the SIR common reference data.

The code automatically:

- Generates local stochastic realizations.
- Estimates drift and diffusion covariance.
- Performs sparse SINDy regression.
- Reconstructs the identified stochastic trajectories.
- Computes coefficient errors, trajectory RMSE, and computational time.
- Stores the numerical results.

### Main Parameters

The main script allows the user to modify:

- `methods`
- `M_values`
- `N_values`
- `R_values`
- `library_configs`
- `lambda`
- `trainRatio`
- `max_iter`
- `seed_value`

The SIR model parameters are `beta`, `gamma`, and `sigma`.

Diffusion polynomial libraries of degree at least four are required to represent the active covariance terms.

### Output

The numerical results are stored in the corresponding Approach A – SIR output directory.

The saved simulation workspaces contain the identified coefficients, coefficient errors, reconstructed trajectories, trajectory RMSE, and computational times.

---

## Trajectory Reconstruction and Validation

The identified stochastic trajectories are simulated using Euler–Maruyama and the Wiener increments of the corresponding reference trajectories.

The drift is reconstructed from the identified SINDy coefficients.

For both the Kubo and SIR models, the diffusion is reconstructed using the known analytical structure of the noise term, with its intensity estimated from the identified diffusion covariance coefficients.

Trajectory reconstruction accuracy is evaluated using the root mean square error (RMSE) between the reference and reconstructed trajectories.

A chronological training/validation split is used for the sparse regression, with a default training fraction of 80%.

The reported full-trajectory RMSE is computed over the complete reconstructed trajectory.

---

## MATLAB Requirements

The implementation requires MATLAB and the polynomial library and sparse regression routines used by SINDy, including `poolData` and `sparsifyDynamics`. [4,5]

### Statistics and Machine Learning Toolbox

Approach B requires the Statistics and Machine Learning Toolbox for neighborhood searches using:

- `KDTreeSearcher`
- `rangesearch`

### Parallel Computing Toolbox

The Parallel Computing Toolbox is required when parallel ensemble generation is enabled:

```matlab
useParallel = true;
```

Parallel execution can be disabled by setting:

```matlab
useParallel = false;
```

---

## Reproducibility

The random seed is fixed in the main scripts using:

```matlab
rng(seed_value, 'twister');
```

Approach B generates and saves common reference trajectories and their corresponding Wiener increments.

These reference data are subsequently loaded by Approach A to ensure consistent trajectory reconstruction and comparison between the two approaches.

Existing reference trajectories and stochastic ensembles are loaded when available, avoiding unnecessary regeneration.

The main simulation parameters, identified coefficients, reconstructed trajectories, and numerical results are saved in the corresponding output directories.

For reproducibility, the same model parameters and simulation configurations should be used when comparing Approach A and Approach B.

## Acknowledgments

The authors DB, DC, RD, IS, and MT are members of the INdAM Research Group GNCS. This research activity of DB, DC, RD, and IS falls within the activities of PRIN-MUR 2022 project
``Stochastic numerical modelling for sustainable innovation”, CUP: E53D23017940001, granted by the Italian Ministry of University and Research within the framework of the Call relating to the scrolling of the final rankings of the PRIN 2022 call. Separately, the work of MT was supported by the Italian Ministry of University and Research (MUR) through a PhD grant PNRR DM351/22.  This work has also been supported by the GNCS-INdAM projects.

## References

[1] D. Breda, D. Conte, R. D’Ambrosio, I. Santaniello, M. Tanveer, *Sparse Identification of Nonlinear Dynamics for Stochastic Delay Differential Equations*, Journal of Computational and Applied Mathematics, **479**, 117247 (2026). https://doi.org/10.1016/j.cam.2025.117247

[2] L. Boninsegna, F. Nüske, C. Clementi, *Sparse Learning of Stochastic Dynamical Equations*, Journal of Chemical Physics, **148**, 241723 (2018). https://doi.org/10.1063/1.5018409

[3] M. Wanner, I. Mezić, *On Higher Order Drift and Diffusion Estimates for Stochastic SINDy*, SIAM Journal on Applied Dynamical Systems, **23**(2), 1504–1539 (2024). https://doi.org/10.1137/23M1567011

[4] S. L. Brunton, J. N. Kutz, *Data-Driven Science and Engineering: Machine Learning, Dynamical Systems, and Control*, Cambridge University Press (2019). https://doi.org/10.1017/9781108380690

[5] S. L. Brunton, J. L. Proctor, J. N. Kutz, *Discovering Governing Equations from Data by Sparse Identification of Nonlinear Dynamical Systems*, Proceedings of the National Academy of Sciences, **113**(15), 3932–3937 (2016). https://doi.org/10.1073/pnas.1517384113

[6] R. D’Ambrosio, Numerical Approximation of Ordinary Differential Problems: From Deterministic
to Stochastic Numerical Methods, Springer Nature Switzerland (2023)
