"""
mnist_loader.py
~~~~~~~~~~~~~~~

Loads the MNIST data in the format used by Nielsen's code.

load_data_wrapper() returns (training_data, validation_data, test_data):
  * training_data: list of 50,000 (x, y) pairs, x a (784, 1) array and
    y a (10, 1) one-hot array
  * validation_data / test_data: lists of 10,000 (x, label) pairs,
    label an integer 0-9
"""

import gzip
import os
import pickle

import numpy as np

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "data", "mnist.pkl.gz")


def load_data(fn=DEFAULT_PATH):
    with gzip.open(fn, "rb") as f:
        return pickle.load(f, encoding="latin1")


def load_data_wrapper(fn=DEFAULT_PATH):
    tr_d, va_d, te_d = load_data(fn)
    training_data = [(np.reshape(x, (784, 1)), vectorized_result(y))
                     for x, y in zip(tr_d[0], tr_d[1])]
    validation_data = [(np.reshape(x, (784, 1)), int(y))
                       for x, y in zip(va_d[0], va_d[1])]
    test_data = [(np.reshape(x, (784, 1)), int(y))
                 for x, y in zip(te_d[0], te_d[1])]
    return training_data, validation_data, test_data


def vectorized_result(j):
    e = np.zeros((10, 1))
    e[j] = 1.0
    return e
