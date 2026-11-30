import json
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt

from formant_synthesis import formants, fs, gen_sawtooth, gen_whitenoise, save_signal

def plosives(sig):
    dt = 1 # sampling interval is one -> time unit is sample number
    bb, aa = signal.butter(3, 0.25, fs=1/dt)
    return signal.dimpulse((bb, aa, dt), n=25)

def fricatives(sig):
    pass

def affricates(sig):
    pass

def nasals(sig):
    pass

def approximants_taps(sig):
    pass

if __name__ == "__main__":
    # t = np.linspace(0, 1, fs)

    t, y = plosives(None)
    print(t, y)

    save_signal(np.squeeze(y), "plosives.wav")

    plt.plot(t, np.squeeze(y))
    plt.show()