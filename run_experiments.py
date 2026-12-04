"""
run_experiments.py
~~~~~~~~~~~~~~~~~~

Part 2 of Lab 5: train three networks and record per-epoch training /
evaluation cost and accuracy.

  Experiment | Training data  | L2 regularization
  -----------+----------------+------------------
       A     |  1,000 images  | none (lambda = 0)
       B     |  1,000 images  | lambda = 5
       C     | 50,000 images  | lambda = 5

All three use Nielsen's Chapter 3 setup: a 784-30-10 network,
cross-entropy cost, learning rate 0.5, mini-batch size 10, and the
10,000 MNIST test images as the evaluation data.

Usage:
    python run_experiments.py            # all three, 400 epochs
    python run_experiments.py C --epochs 30
"""

import argparse
import json
import os
import random
import time

import numpy as np

import mnist_loader
import network2

EXPERIMENTS = {
    "A": {"n_train": 1000, "lmbda": 0.0, "label": "A: 1,000 images, no regularization"},
    "B": {"n_train": 1000, "lmbda": 5.0, "label": "B: 1,000 images, λ = 5"},
    "C": {"n_train": 50000, "lmbda": 5.0, "label": "C: 50,000 images, λ = 5"},
}

ETA = 0.5
MINI_BATCH = 10
HIDDEN = 30
SEED = 470

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")


def run(name, epochs, training_data, test_data):
    cfg = EXPERIMENTS[name]
    random.seed(SEED)
    np.random.seed(SEED)
    net = network2.Network([784, HIDDEN, 10], cost=network2.CrossEntropyCost)
    print(f"\n=== Experiment {cfg['label']} | {epochs} epochs ===", flush=True)
    start = time.time()
    ec, ea, tc, ta = net.SGD(training_data[:cfg["n_train"]], epochs, MINI_BATCH, ETA,
                             lmbda=cfg["lmbda"], evaluation_data=test_data,
                             monitor_evaluation_cost=True,
                             monitor_evaluation_accuracy=True,
                             monitor_training_cost=True,
                             monitor_training_accuracy=True)
    result = {
        "experiment": name, **cfg, "epochs": epochs, "eta": ETA,
        "mini_batch_size": MINI_BATCH, "hidden_neurons": HIDDEN, "seed": SEED,
        "n_eval": len(test_data), "seconds": round(time.time() - start, 1),
        "evaluation_cost": ec, "evaluation_accuracy": ea,
        "training_cost": tc, "training_accuracy": ta,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"experiment_{name}.json"), "w") as f:
        json.dump(result, f, ensure_ascii=False)
    print(f"Experiment {name} done in {result['seconds']} s", flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("experiments", nargs="*", default=list(EXPERIMENTS))
    p.add_argument("--epochs", type=int, default=400)
    args = p.parse_args()
    training_data, _, test_data = mnist_loader.load_data_wrapper()
    for name in args.experiments:
        run(name, args.epochs, training_data, test_data)
