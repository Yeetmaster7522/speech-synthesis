import json
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt

from formant_synthesis import formants, fs, gen_sawtooth, gen_whitenoise

def save_signal(sig, fp):
    data = np.int16(sig * 32767)
    wavfile.write(fp, fs, data)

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
    t = np.linspace(0, 1, fs)

    y = gen_whitenoise(t)

    save_signal(y, "plosives.wav")

    plt.plot(y)
    plt.show()