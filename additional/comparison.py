import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

files = [
    "recordings/k.wav",
    # "tests/test5.wav",
    # "tests/test6.wav",
    # "tests/test8.wav",
    "tests/test9.wav",
    "tests/test10.wav",
    "tests/test11.wav"
]

signals = [
    sf.read(f) for f in files
]

fig, axs = plt.subplots(len(signals))
fig.suptitle(f"Comparison of {len(signals)} signals")
for i in range(len(signals)):
    signal = signals[i][0]
    sample_rate = signals[i][1]
    axs[i].plot(
        np.arange(signal.shape[0]) / sample_rate, 
        signal
    )

plt.show()

# signal, sample_rate = sf.read("k.wav")
# signal2, sample_rate2 = sf.read("test3.wav")

# fig, axs = plt.subplots(2)
# fig.suptitle("Signal 1 and signal 2")
# print(len(signal), np.arange(len(signal)), np.arange(len(signal)) / sample_rate)
# axs[0].plot(np.arange(len(signal)) / sample_rate, signal)
# axs[1].plot(np.arange(len(signal2)) / sample_rate2, signal2)
# plt.show()