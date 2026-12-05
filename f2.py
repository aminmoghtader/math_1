import matplotlib
matplotlib.use('TkAgg')
import numpy as np
import matplotlib.pyplot as plt

# Sampling parameters
fs = 500
duration = 2

t = np.arange(0, duration, 1/fs)

# Construct signal
signal = (
    3 * np.sin(2*np.pi*5*t)
    + 2 * np.sin(2*np.pi*15*t)
    + np.sin(2*np.pi*30*t)
)

# FFT
N = len(signal)

fft_result = np.fft.rfft(signal)
frequencies = np.fft.rfftfreq(N, d=1/fs)

# Amplitude spectrum
amplitude = np.abs(fft_result) * 2 / N
amplitude[0] /= 2

# Plot time-domain signal
plt.figure(figsize=(12, 4))
plt.plot(t[:300], signal[:300])
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Original Signal")
plt.grid()
plt.show()

# Plot frequency spectrum
plt.figure(figsize=(12, 4))
plt.plot(frequencies, amplitude)
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.title("FFT Frequency Spectrum")
plt.xlim(0, 50)
plt.grid()
plt.show()

# Find dominant frequencies
indices = np.argsort(amplitude[1:])[-3:] + 1
indices = indices[np.argsort(amplitude[indices])[::-1]]

print("Detected frequencies:")
for i in indices:
    print(
        f"Frequency: {frequencies[i]:.2f} Hz, "
        f"Amplitude: {amplitude[i]:.2f}"
    )
