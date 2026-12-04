"""
Input: phoneme /a/ ->
specify formants (F1=850Hz, F2=1610) ->
generate source signal
    periodic pulse (voiced) <
    noise (unvoicede) 
    ->
apply filters (formants) ->
synthesised speech
"""

import json
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib.pyplot as plt

# load formants.json
with open("formant_synthesis/formants.json", "r") as f:
    formants = json.load(f)

# samples per second
fs = 16000

def gen_sawtooth(f, t=1):
    return signal.sawtooth(2 * np.pi * f * np.linspace(0, t, fs))

def gen_sine(f, t=1):
    return np.sin(2 * np.pi * f * np.linspace(0, t, fs))

def gen_square(f, t=1):
    return signal.square(2 * np.pi * f * np.linspace(0, t, fs))

def gen_triangle(f, t=1):
    return signal.sawtooth(2 * np.pi * f * np.linspace(0, t, fs), 0.5)

def gen_whitenoise():
    return np.random.uniform(-1, 1, fs)

def gen_noise_burst(duration=0.04):
    n = int(fs * duration)
    burst = np.random.uniform(-1, 1, n)

    return burst

def plosive_envelope(noise, decay=6):
    t = np.linspace(0, 1, len(noise))
    envelope = np.exp(-decay * t)
    return noise * envelope


def butter_bandpass(sig, order, low, high):
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfilt(sos, sig)

def synth_vowel(x, vowel):
    outputs = []

    # filter for each vowel formant
    # bandwidth determines how wide the formant is
    for freq, bandwidth in formants[vowel]:
        # get Q
        Q = freq / bandwidth

        # get numerator coefficients and denominator coefficients
        # create resonant bandpass filter centred at freq and bandwidths
        b, a = signal.iirpeak(freq, Q, fs=fs)
        
        # apply filter
        y = signal.lfilter(b, a, x)
        outputs.append(y)

    # combine individual formants
    return np.sum(outputs, axis=0)

def synth_consonant(x, consonant, order=5):
    low, high = formants[consonant]
    
    return butter_bandpass(x, order, low, high)

def save_signal(sig, fp):
    data = np.int16(sig * 32767)
    wavfile.write(fp, fs, data)

if __name__ == "__main__":
    duration = 0.1
    frequency = 210
    vol_ratio = 0.5

    t = np.linspace(0, duration, fs)

    sig = gen_sawtooth(frequency, duration)
    
    noise = gen_noise_burst()
    noise = plosive_envelope(noise)

    sig = sig * vol_ratio + noise * (1-vol_ratio)
    sig = sig / np.max(np.abs*(sig))

    # filtered_sig = synth_vowel(sig, "a")
    filtered_sig = synth_consonant(sig, "p")
    
    save_signal(sig, "source_sig.wav")
    save_signal(filtered_sig, "filtered_sig.wav")

    fig, axs = plt.subplots(2)
    fig.suptitle("Source signal and filtered signal")
    # axs[0].plot(t, sig)
    # axs[1].plot(t, filtered_sig)
    axs[0].plot(np.arange(len(sig)) / fs, sig)
    axs[1].plot(np.arange(len(filtered_sig)) / fs, filtered_sig)
    plt.show()