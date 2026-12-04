"""
Builds LAB_5.ipynb and runs every code cell in one shared namespace,
storing printed output and matplotlib figures as cell outputs (Jupyter
isn't needed to produce it). Figures are also saved under plots/.
"""

import base64
import contextlib
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

cells = []


def md(text):
    cells.append(("markdown", text.strip("\n")))


def code(text):
    cells.append(("code", text.strip("\n")))


md(r"""
# Lab 5: Chapter 3 experiments

**COSC 470 — Artificial Intelligence**

Based on Chapter 3 of Michael Nielsen's *Neural Networks and Deep Learning* ("Improving the way neural networks learn").

* **Part 1** — recreate the learning-slowdown graphs from the start of the chapter.
* **Part 2** — train on different amounts of data, with and without L2 regularization, to pinpoint when overfitting starts.

The network code is in `network2.py` (cross-entropy cost, L2 regularization, 1/√n weight initialization, per-epoch monitoring). The Part 2 training runs are done by `run_experiments.py`, which saves every epoch's numbers to `results/`; this notebook loads those files and plots them.
""")

code(r"""
import json
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
COLORS = {"A": "#d1495b", "B": "#2e78d2", "C": "#2a8a57"}
""")

md(r"""
## Part 1 — The learning slowdown

Nielsen's toy example: a single sigmoid neuron with one input. We feed it the input **1** and want it to output **0**, training with gradient descent on the **quadratic cost** C = (y − a)² / 2 with learning rate η = 0.15 for 300 epochs.

* **Case 1:** starting weight 0.6, bias 0.9 → initial output ≈ 0.82. The neuron learns quickly.
* **Case 2:** starting weight 2.0, bias 2.0 → initial output ≈ 0.98. The neuron is *badly* wrong, yet it barely learns for the first ~150 epochs.

The reason: with quadratic cost, ∂C/∂w = (a − y)·σ′(z)·x. When the output is near 1, σ′(z) is tiny, so the gradient — and the learning — is tiny too.
""")

code(r"""
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def train_neuron(w, b, eta, epochs, cost="quadratic", x=1.0, y=0.0):
    # Gradient descent on one sigmoid neuron; returns cost and output per epoch (epoch 0 = start).
    costs, outputs = [], []
    for epoch in range(epochs + 1):
        a = sigmoid(w * x + b)
        if cost == "quadratic":
            costs.append(0.5 * (y - a) ** 2)
            delta = (a - y) * a * (1 - a)          # (a - y) * sigma'(z)
        else:                                       # cross-entropy
            costs.append(-(y * np.log(a) + (1 - y) * np.log(1 - a)))
            delta = a - y                           # sigma'(z) cancels out
        outputs.append(a)
        w -= eta * delta * x
        b -= eta * delta
    return np.array(costs), np.array(outputs)

EPOCHS = 300
starts = [(0.6, 0.9), (2.0, 2.0)]
quad = [train_neuron(w, b, eta=0.15, epochs=EPOCHS) for w, b in starts]

for (w, b), (c, a) in zip(starts, quad):
    print(f"w={w}, b={b}: output {a[0]:.3f} -> {a[-1]:.3f}, cost {c[0]:.4f} -> {c[-1]:.4f}, "
          f"cost after 150 epochs {c[150]:.4f}")
""")

code(r"""
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
for col, ((w, b), (c, a)) in enumerate(zip(starts, quad)):
    axes[0, col].plot(c, color="#2e78d2", lw=2)
    axes[0, col].set_title(f"Starting weight {w}, bias {b} (initial output {a[0]:.2f})")
    axes[0, col].set_ylim(0, 0.5)
    axes[0, col].set_ylabel("Cost")
    axes[1, col].plot(a, color="#d1495b", lw=2)
    axes[1, col].set_ylim(0, 1)
    axes[1, col].set_ylabel("Output")
    axes[1, col].set_xlabel("Epoch")
for ax in axes.flat:
    ax.set_xlim(0, EPOCHS)
fig.suptitle("Learning slowdown: one sigmoid neuron, quadratic cost, η = 0.15", fontsize=13)
fig.tight_layout()
fig.savefig("plots/part1_learning_slowdown.png", bbox_inches="tight")
plt.show()
""")

md(r"""
### The fix: cross-entropy cost

The chapter then swaps in the **cross-entropy cost**. Its gradient is ∂C/∂w = (a − y)·x — the σ′(z) term cancels — so the neuron learns *fastest* when it's *most* wrong. Nielsen uses η = 0.005 for these graphs; with the same starting points, case 2 no longer has a long flat stretch.
""")

code(r"""
xent = [train_neuron(w, b, eta=0.005, epochs=EPOCHS, cost="cross-entropy") for w, b in starts]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (w, b), (c, a) in zip(axes, starts, xent):
    ax.plot(c, color="#2a8a57", lw=2)
    ax.set_title(f"Starting weight {w}, bias {b}")
    ax.set_xlabel("Epoch")
    ax.set_xlim(0, EPOCHS)
axes[0].set_ylabel("Cost")
fig.suptitle("Same neuron with cross-entropy cost, η = 0.005 — no slowdown", fontsize=13)
fig.tight_layout()
fig.savefig("plots/part1_cross_entropy_fix.png", bbox_inches="tight")
plt.show()

for (w, b), (c, a) in zip(starts, xent):
    print(f"w={w}, b={b}: output {a[0]:.3f} -> {a[-1]:.3f}")
""")

md(r"""
## Part 2 — When does overfitting begin?

| Experiment | Training data | L2 regularization |
|---|---:|---:|
| A | 1,000 images | None |
| B | 1,000 images | λ = 5 |
| C | 50,000 images | λ = 5 |

Setup for all three (Nielsen's Chapter 3 settings): 784-30-10 network, cross-entropy cost, η = 0.5, mini-batch size 10, **400 epochs**, same random seed. The evaluation data is the 10,000-image MNIST test set. Training cost includes the L2 term (λ/2n)·Σw², as in Nielsen's `network2.py`.

Run `python run_experiments.py` to regenerate `results/experiment_*.json` (about 10 minutes, almost all of it for C).
""")

code(r"""
runs = {}
for name in "ABC":
    with open(f"results/experiment_{name}.json") as f:
        runs[name] = json.load(f)

for name, r in runs.items():
    print(f"{r['label']:38s} epochs={r['epochs']}  eta={r['eta']}  batch={r['mini_batch_size']}  "
          f"train time {r['seconds']:.0f}s")
""")

code(r"""
def plot_metric(key, title, ylabel, filename, percent=False, log=False):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, r in runs.items():
        vals = np.array(r[key], dtype=float)
        if percent:
            n = r["n_train"] if key.startswith("training") else r["n_eval"]
            vals = 100 * vals / n
        ax.plot(range(1, len(vals) + 1), vals, label=r["label"], color=COLORS[name], lw=1.6)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xlim(1, max(len(r[key]) for r in runs.values()))
    if log:
        ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"plots/{filename}", bbox_inches="tight")
    plt.show()

plot_metric("training_cost", "Cost on the training data", "Cost (log scale)",
            "part2_training_cost.png", log=True)
""")

code(r"""
plot_metric("training_accuracy", "Accuracy on the training data", "Accuracy (%)",
            "part2_training_accuracy.png", percent=True)
""")

code(r"""
plot_metric("evaluation_cost", "Cost on the evaluation (test) data", "Cost",
            "part2_evaluation_cost.png")
""")

code(r"""
plot_metric("evaluation_accuracy", "Accuracy on the evaluation (test) data", "Accuracy (%)",
            "part2_evaluation_accuracy.png", percent=True)
""")

md(r"""
### Pinpointing where overfitting begins

Two signals from the chapter:

1. **Evaluation cost** stops falling and starts rising — the network is getting *less* confident on unseen data even as training cost keeps dropping.
2. **Evaluation accuracy** stops improving while **training accuracy** keeps climbing toward 100%.

The table below finds both points for each experiment, plus the gap between training and test accuracy at the end.
""")

code(r"""
def summarize(r):
    ec = np.array(r["evaluation_cost"])
    ea = 100 * np.array(r["evaluation_accuracy"]) / r["n_eval"]
    ta = 100 * np.array(r["training_accuracy"]) / r["n_train"]
    min_cost_epoch = int(ec.argmin()) + 1
    best_acc_epoch = int(ea.argmax()) + 1
    hit_100 = np.where(ta >= 100)[0]
    return {
        "min eval cost (epoch)": f"{ec.min():.3f} ({min_cost_epoch})",
        "final eval cost": f"{ec[-1]:.3f}",
        "best test acc (epoch)": f"{ea.max():.2f}% ({best_acc_epoch})",
        "final test acc": f"{ea[-1]:.2f}%",
        "final train acc": f"{ta[-1]:.2f}%",
        "train acc first 100%": str(int(hit_100[0]) + 1) if len(hit_100) else "never",
        "final train-test gap": f"{ta[-1] - ea[-1]:.2f} pts",
    }

summary = {name: summarize(r) for name, r in runs.items()}
rows = list(next(iter(summary.values())).keys())
print(f"{'':26s}" + "".join(f"{name:>20s}" for name in summary))
for row in rows:
    print(f"{row:26s}" + "".join(f"{summary[n][row]:>20s}" for n in summary))
""")

md(r"""
### Discussion

__DISCUSSION__
""")


def run_and_build():
    os.chdir(HERE)
    os.makedirs("plots", exist_ok=True)
    ns = {}
    figs_out = []

    def fake_show(*a, **k):
        for num in plt.get_fignums():
            fig = plt.figure(num)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight")
            figs_out.append(base64.b64encode(buf.getvalue()).decode())
        plt.close("all")

    plt.show = fake_show
    nb_cells = []
    count = 0
    for kind, src in cells:
        lines = src.splitlines(keepends=True)
        if kind == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": lines})
            continue
        count += 1
        figs_out.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(src, f"<cell {count}>", "exec"), ns)
        outputs = []
        if out.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout",
                            "text": out.getvalue().splitlines(keepends=True)})
        for img in figs_out:
            outputs.append({"output_type": "display_data", "metadata": {},
                            "data": {"image/png": img, "text/plain": ["<Figure>"]}})
        nb_cells.append({"cell_type": "code", "execution_count": count, "metadata": {},
                         "outputs": outputs, "source": lines})
        print(out.getvalue(), end="")
    nb = {"cells": nb_cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"}},
        "nbformat": 4, "nbformat_minor": 5}
    with open("LAB_5.ipynb", "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    return ns


if __name__ == "__main__":
    import sys
    discussion_file = os.path.join(HERE, "discussion.md")
    if os.path.exists(discussion_file):
        text = open(discussion_file).read().strip()
        cells[:] = [(k, s.replace("__DISCUSSION__", text)) for k, s in cells]
    run_and_build()
