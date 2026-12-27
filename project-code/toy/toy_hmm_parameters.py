"""
True parameters of the toy discrete HMM (3 hidden states, 4 symbols).

Constants only: no functions, no prints. The algorithms are in toy_hmm.py; shapes follow the
conventions at the top of that file.
"""
import numpy as np

from toy_hmm import validate_hmm_parameters


STATES = ["S1", "S2", "S3"]
SYMBOLS = ["A", "B", "C", "D"]

pi = np.array([0.6, 0.3, 0.1])  # Initial state probabilities

A = np.array([
    [0.7, 0.2, 0.1],  # Transition probabilities from S1
    [0.1, 0.3, 0.6],  # Transition probabilities from S2
    [0.2, 0.3, 0.5]   # Transition probabilities from S3
])

B = np.array([
    [0.7, 0.1, 0.1, 0.1],  # Emission probabilities for S1
    [0.1, 0.7, 0.1, 0.1],  # Emission probabilities for S2
    [0.1, 0.1, 0.4, 0.4]   # Emission probabilities for S3
])


assert B.shape[1] == len(SYMBOLS), "B must have one column per symbol"
validate_hmm_parameters(pi, A, B)
