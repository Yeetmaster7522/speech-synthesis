import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import os

files = ["recordings/z.wav"]

with os.scandir("tests") as entries:
    files += [f"tests/{entry.name}" for entry in entries if entry.is_file()]
print(files)

signals = [sf.read(f) for f in files]

fig, axs = plt.subplots(len(signals), 2)
fig.suptitle(f"Comparison of signals over time and frequencies")

for i in range(len(signals)):
    signal = signals[i][0]
    sample_rate = signals[i][1]

    axs[i][0].set_title(files[i])
    axs[i][1].set_title(files[i])

    axs[i][0].plot(
        np.arange(signal.shape[0]) / sample_rate,
        signal
    )
    axs[i][0].set(xlabel="Time", ylabel="Magnitude")

    axs[i][1].plot(
        np.fft.rfftfreq(signal.shape[0], 1 / sample_rate),
        np.abs(np.fft.rfft(signal))
    )
    axs[i][1].set(xlabel="Frequency", ylabel="Magnitude")

plt.show()