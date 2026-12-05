import matplotlib
matplotlib.use('TkAgg')
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-np.pi, np.pi, 1000)

def fourier_x2(x, N):
    result = np.pi**2 / 3

    for n in range(1, N + 1):
        an = 4 * (-1)**n / n**2
        result += an * np.cos(n * x)

    return result

plt.plot(x, x**2, "k--", label="Original x²")

for N in [1, 3, 10, 30]:
    plt.plot(x, fourier_x2(x, N), label=f"N={N}")

plt.title("Fourier Series of x²")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.legend()
plt.grid()
plt.show()

import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-np.pi, np.pi, 2000)

# Square wave
f = np.where(x >= 0, 1, -1)

def fourier_step(x, N):
    result = np.zeros_like(x)

    for n in range(1, N + 1, 2):
        result += (4 / np.pi) * np.sin(n*x) / n

    return result

fig, axes = plt.subplots(3, 1, figsize=(10, 10))

for ax, N in zip(axes, [3, 15, 100]):
    approx = fourier_step(x, N)

    ax.plot(x, f, 'k--', label='Original')
    ax.plot(x, approx, label=f'Fourier N={N}')

    ax.set_title(f'Fourier Approximation: N={N}')
    ax.grid()
    ax.legend()

plt.tight_layout()
plt.show()
