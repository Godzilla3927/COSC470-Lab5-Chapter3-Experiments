# COSC 470 — Lab 5: Chapter 3 experiments

Caleb Bodkin · Samford University · COSC 470 Artificial Intelligence

These experiments come from Chapter 3 of Michael Nielsen's *Neural Networks and Deep Learning* ("Improving the way neural networks learn"). **Open [`LAB_5.ipynb`](LAB_5.ipynb)** for the full code, plots and discussion.

## Part 1 — Learning slowdown

A single sigmoid neuron (input 1, target 0) is trained with quadratic cost and η = 0.15. It starts in two places: w = 0.6, b = 0.9 and w = 2.0, b = 2.0. In the second case the starting output is badly wrong (0.98), but the neuron hardly learns for about 150 epochs, because σ′(z) is close to 0.

![Learning slowdown](plots/part1_learning_slowdown.png)

With cross-entropy cost the σ′(z) term cancels out of the gradient, and the slowdown goes away:

![Cross-entropy fix](plots/part1_cross_entropy_fix.png)

## Part 2 — When does overfitting begin?

| Experiment | Training data | L2 regularization |
|---|---:|---:|
| A | 1,000 images | None |
| B | 1,000 images | λ = 5 |
| C | 50,000 images | λ = 5 |

All three runs use the same settings: a 784-30-10 network, cross-entropy cost, η = 0.5, mini-batch size 10, and 400 epochs. They are evaluated on the 10,000 MNIST test images.

| | A | B | C |
|---|---:|---:|---:|
| Min evaluation cost (epoch) | 0.760 (6) | 0.947 (275) | 0.810 (1) |
| Best test accuracy (epoch) | 87.68% (20) | 88.13% (160) | 96.61% (134) |
| Final test accuracy | 87.12% | 87.25% | 95.93% |
| Final training accuracy | 100.00% | 95.30% | 96.99% |
| Training accuracy first hits 100% | epoch 19 | never | never |
| Final train − test gap | 12.9 pts | 8.1 pts | 1.1 pts |

**Takeaway:** With 1,000 images and no regularization (A), overfitting begins around **epoch 15–20**. By then training accuracy has reached 100%, test accuracy has peaked, and evaluation cost has been rising since epoch 6. L2 regularization (B) stops the memorizing but makes training noisy. More data (C) nearly closes the gap and raises test accuracy by about 9 points.

| Training cost | Training accuracy |
|---|---|
| ![](plots/part2_training_cost.png) | ![](plots/part2_training_accuracy.png) |

| Evaluation cost | Evaluation accuracy |
|---|---|
| ![](plots/part2_evaluation_cost.png) | ![](plots/part2_evaluation_accuracy.png) |

## Files

| File | What it is |
|---|---|
| `LAB_5.ipynb` | The lab: Part 1 code, Part 2 plots, results table and discussion |
| `network2.py` | Chapter 3 network: cross-entropy/quadratic cost, L2 regularization, 1/√n weight init, per-epoch monitoring (mini-batches vectorized for speed) |
| `mnist_loader.py` | Loads `data/mnist.pkl.gz` |
| `run_experiments.py` | Trains experiments A, B, C and saves per-epoch numbers to `results/` |
| `results/` | `experiment_{A,B,C}.json` (every epoch's costs and accuracies) and training logs |
| `plots/` | All figures |
| `build_notebook.py` | Rebuilds and runs `LAB_5.ipynb` from the saved results |

## Reproduce

```bash
pip install numpy matplotlib
python run_experiments.py      # ~10 min (A and B take ~35 s each; C takes the rest)
python build_notebook.py       # regenerates the notebook and plots
```

The random seed is fixed at 470.
