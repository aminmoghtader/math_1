import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

# Sample data
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [4, 5]
])

# Compute RBF Kernel Matrix
K = rbf_kernel(X, gamma=0.1)

print("Kernel Matrix:")
print(K)

# Check symmetry
print("Symmetric:", np.allclose(K, K.T))

# Eigenvalues
eigenvalues = np.linalg.eigvalsh(K)

print("Eigenvalues:")
print(eigenvalues)

# Positive Semidefinite check
print(
    "Positive Semidefinite:",
    np.all(eigenvalues >= -1e-10)
)

