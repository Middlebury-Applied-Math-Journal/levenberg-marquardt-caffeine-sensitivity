# Initial-Guess Sensitivity of Gauss–Newton and Levenberg–Marquardt for Caffeine Pharmacokinetics
Caffeine absorption and elimination rates appear in one-compartment pharmacokinetic models nonlinearly, so we must estimate them using a nonlinear least squares framework. We investigate how sensitive the Levenberg–Marquardt Method is to initial guesses for these rates, and we compare it with Gauss–Newton, to understand the effect of Levenberg--Marquardt's scaling and damping parameter. Using synthetic data with known parameters, we tested both methods across a wide range of initial guesses and noise levels. While Levenberg--Marquardt converges for far more initial guesses than Gauss--Newton, they both converge with similar accuracy. Noise slowed both methods from quadratic to linear convergence, and at higher levels, decreased the amount of successful convergences of Gauss--Newton. Therefore, while the damping parameter doesn't change the convergence rate or the accuracy of Levenberg--Marquardt, it does make the method more reliable than Gauss--Newton.

## Required files structure

- `README.md` — this file
- `article/` — location for the final PDF paper
- `bio/` — location for your bio information and image
- `MATLAB/` – folder holding MATLAB files
    - `experiments/` – folder of code recreating all results in the paper
    - `figures/` – folder containing exported figures
    - `functions/` – folder of function files (the caffeine model, Gauss–Newton, and Levenberg–Marquardt)
    - `old experiments and functions/` – folder containing older experiments and functions from previous checkpoints


# Attribution and AI Disclosure statement
## AI tool usage
- Code: Used Claude to understand MATLAB errors and to understand possible ways to approach coding.
- Figures: Used Claude to enhance figures and to improve formatting.
- Article: Used Claude to generate project ideas, fix the formatting of the article, and to identify grammatical issues in prose. 

## Existing Repositories and Code Resources
All functions were written from scratch using standard MATLAB documentation libraries.
