# Chebyshev Q-KAN Benchmark

**[▶ Interactive demo & results site](https://shnavii11.github.io/chebyshev-qkan-benchmark/)**

> Does the **basis function** inside a quantum neural network matter? A parameter-matched (757 params, 4 qubits, 3 layers) study says yes: swapping SineKAN's Fourier basis for **Chebyshev polynomials** improves Higgs-boson classification by **+0.0126 AUC / +1.85% background rejection**, consistently across three setups. The site has an interactive visualizer of *why*.

This is a preliminary experiment comparing Chebyshev polynomial basis functions against sinusoidal (Fourier) basis functions for Quantum Kolmogorov Arnold Networks (Q-KAN). The task is binary classification on the Higgs Boson dataset. A parameter matched classical MLP is included as a baseline.

The main question I wanted to answer: does swapping SineKAN's Fourier basis for Chebyshev polynomials actually help, and if so, why?

Short answer: yes, consistently, across three separate experimental setups. The gap is small but it shows up every time.

## What this repo contains

`chebyshev_qkan_benchmark.py` is the main script. It trains all three models (Chebyshev Q-KAN, SineKAN, MLP) under identical conditions and produces comparison plots. Everything else in this repo is earlier iterations that led to the final version.

## The comparison is fair

Both Q-KAN models share the exact same:
- Circuit topology (4 qubits, 3 layers, ring CNOT entanglement)
- Number of parameters (757 each)
- Data encoding (3 chunks of 4 qubits = 12 PCA features)
- Training procedure (AdamW, cosine warm restarts, layerwise unfreezing)
- Regularization (BatchNorm, dropout, decaying noise augmentation)
- Data splits and random seeds
- Early stopping criteria (best validation AUC, patience 12)

The only thing that changes between the two is what happens inside the angle computation: Chebyshev polynomials T0 through T4, or Fourier terms sin/cos up to the second harmonic.

## Results

| Model | AUC | Accuracy | BG Rejection at 30% Signal Eff |
|-------|-----|----------|-------------------------------|
| Chebyshev Q-KAN | 0.6452 | 0.6016 | 0.8580 |
| SineKAN | 0.6326 | 0.5971 | 0.8395 |
| MLP (classical) | 0.6425 | 0.6000 | 0.8404 |

Chebyshev Q-KAN beats SineKAN by +0.0126 AUC and +1.85% background rejection. It also edges out the classical MLP by +0.0027 AUC.

These are 4 qubit simulations with 757 parameters total, so the absolute numbers are not meant to compete with classical state of the art. The point is to show that within the same quantum circuit structure, the choice of basis function matters and Chebyshev is the better choice.

## Why Chebyshev works better here

Chebyshev polynomials are minimax optimal on the interval [-1, 1]. That means among all polynomials of the same degree, they minimize the worst case approximation error on that interval. Since we scale our input features to [-0.95, 0.95] before feeding them into the circuit, the data naturally lives in Chebyshev's sweet spot.

Quantum rotation gates (Rx, Ry, Rz) take angle inputs. The Q-KAN edge function maps a classical input x to a rotation angle theta through a weighted sum of basis functions. Chebyshev polynomials give you smooth, well behaved polynomial transformations in the [-1, 1] range without the oscillatory behavior that Fourier terms can introduce. This seems to make the optimization landscape easier to navigate.

The gradient variance plots also suggest that Chebyshev maintains slightly more stable gradients throughout training, which is relevant for barren plateau mitigation in variational circuits.

## How I got here (v1, v2, v3)

I went through three iterations before settling on the final setup.

### Version 1

This was my first attempt at a fair comparison. I used 20k samples, PCA 12, 3 circuit layers, batch size 64, plain Adam optimizer, and trained for 50 epochs. Model selection was based on validation loss.

Results: Chebyshev 0.6410 AUC vs SineKAN 0.6266 (+0.0144)

The gap was the largest here but the methodology was the weakest. Both models overfit quite heavily and I was selecting models based on val loss instead of val AUC, which is not ideal for a classification task. The training setup was too simple and the results had more variance than I was comfortable with.

### Version 2

I tried to fix the overfitting by adding more regularization: switched to AdamW, added BatchNorm, dropout, noise augmentation, and early stopping on val AUC instead of val loss. I also increased the dataset to 30k samples and tried 4 circuit layers to see if more depth would help.

But I also made a mistake: I reduced PCA to 8 components, which only captured 51% of the variance (down from 67% with PCA 12). I was losing too much information before it even reached the circuit. The 4 layers also made overfitting worse, not better.

Results: Chebyshev 0.6462 AUC vs SineKAN 0.6344 (+0.0119)

Chebyshev still won but the MLP nearly caught up (0.6374 AUC). The lesson was that more layers are not always better on a simulator with limited data, and throwing away half your variance in preprocessing is obviously bad.

### Version 3 (final)

I went back to PCA 12 and 3 layers (which worked better in v1) but kept all the good training improvements from v2: AdamW with separate learning rates for quantum and classical parameters, cosine annealing with warm restarts, stronger weight decay on quantum parameters (1e-3), higher dropout (0.2), decaying noise augmentation, and early stopping on val AUC with patience 12.

Results: Chebyshev 0.6452 AUC vs SineKAN 0.6326 (+0.0126)

This gave the most stable training curves, the best background rejection (0.8580), and the most defensible methodology. The delta is a bit smaller than v1 but I trust it more because the training is better controlled.

## Things worth noting

The absolute AUC of 0.645 is modest. The Higgs challenge winners got above 0.8 with classical methods using thousands of features and much larger models. We are running on 4 qubits with 757 parameters. This is a proof of concept, not a state of the art claim.

The gap between Chebyshev and SineKAN (about 1.2% AUC) is consistent across all three runs but it is small enough that a proper statistical analysis with multiple random seeds would strengthen the claim. That is something I plan to do next.

The MLP baseline is very close to Chebyshev (0.6425 vs 0.6452). At this small scale, showing quantum advantage over classical methods is not really the goal. The goal is to show that if you are going to use a Q-KAN, Chebyshev is a better basis choice than Fourier.

The data preprocessing maps features to [-0.95, 0.95], which is the natural domain for Chebyshev polynomials. Both models see the same data, but this domain does favor Chebyshev theoretically. I think this is actually a feature, not a bug, since quantum circuits already work in bounded angle spaces and Chebyshev is designed exactly for that.

## Running it yourself

```
pip install torch pennylane scikit-learn pandas matplotlib
```

You will need the `higgs_60k.csv` file (a 60k row subsample from the UCI Higgs dataset). Then just run:

```
python chebyshev_qkan_benchmark.py
```

It takes about 13 minutes on a laptop CPU. Outputs six plots to the current directory.

## Plots

The script generates:
- `loss_auc_curves.png` Training/validation loss and AUC over epochs
- `roc_curves_comparison.png` ROC curves for all three models
- `edge_functions.png` Learned Chebyshev edge functions showing how the circuit maps inputs to rotation angles
- `gradient_variance.png` Gradient variance comparison between Chebyshev and SineKAN
- `comparison_bars.png` Bar chart comparing AUC, accuracy, and background rejection
- `coefficient_heatmap.png` Magnitude of learned Chebyshev coefficients across layers

## Next steps

- Run with multiple random seeds and report confidence intervals
- Scale to 6 and 8 qubits to see if the Chebyshev advantage grows
- Try other polynomial bases (Legendre, Hermite) for completeness
- Test on a real quantum backend to see how noise affects the comparison
