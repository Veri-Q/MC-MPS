import numpy as np

# Pauli matrices
I2 = np.array([[1, 0], [0, 1]], dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)

# Raising/lowering operators
sigma_plus = 0.5 * (X + 1j * Y)   # [[0, 1], [0, 0]]
sigma_minus = 0.5 * (X - 1j * Y)  # [[0, 0], [1, 0]]

# Hadamard gate
H_gate = (1.0 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)

# Spin-1/2 operators
Sx = 0.5 * X
Sy = 0.5 * Y
Sz = 0.5 * Z
