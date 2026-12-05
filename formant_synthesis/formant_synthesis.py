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
with open("formant_synthesis/phenomes_config.json", "r") as f:
    formants = json.load(f)

# samples per second
fs = 16000

def gen_sawtooth(f, t=1):
    """
    Generates a sawtooth wave
    """
    
    n = int(fs * t)
    time = np.arange(n) / fs

    return signal.sawtooth(2 * np.pi * f * time)

def gen_sine(f, t=1):
    """
    Generates a sine wave
    """
    
    n = int(fs * t)
    time = np.arange(n) / fs

    return np.sin(2 * np.pi * f * time)

def gen_square(f, t=1):
    """
    Generates a square wave
    """
    
    n = int(fs * t)
    time = np.arange(n) / fs

    return signal.square(2 * np.pi * f * time)

def gen_triangle(f, t=1):
    """
    Generates a triangle wave
    """

    n = int(fs * t)
    time = np.arange(n) / fs

    return signal.sawtooth(2 * np.pi * f * time, 0.5)

def gen_noise(duration=1):
    """
    Generates white noise
    """
    
    n = int(fs * duration)
    burst = np.random.uniform(-1, 1, n)

    return burst

def decay_envelope(noise, decay=6):
    """
    Shapes given noise to decay
    """
    
    t = np.linspace(0, 1, len(noise))
    envelope = np.exp(-decay * t)
    return noise * envelope

def adsr_envelope(noise, attack, decay, sustain, release):
    """
    Shapes given noise with ADSR envelope
    """

    return noise


def butter_bandpass(sig, order, low, high):
    """
    Applies a butter bandpass filter on given signal. Filters out unwanted frequency and amplifies wanted frequency
    """
    
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfilt(sos, sig)

def synth_vowel(x, vowel):
    """
    Synthesises vowel from given noise
    """
    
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
    """
    Synthesises consonant from given noise
    """
    
    low, high = formants[consonant]
    
    return butter_bandpass(x, order, low, high)

def save_signal(sig, fp):
    """
    Saves signal to wavfile
    """
    
    data = np.int16(sig * 32767)
    wavfile.write(fp, fs, data)

if __name__ == "__main__":
    # Config
    duration = 1.0
    fundamental = 210
    bandpass_order = 5
    
    saw_vol = 1.0
    noise_vol = 0.0

    saw_decay = 0
    noise_decay = 0
    
    letter = "a"

    # Generate sawtooth and apply shaping
    saw = gen_sawtooth(fundamental, duration)
    saw = decay_envelope(saw, saw_decay)

    # Generate white noise and apply shaping
    noise = gen_noise(duration)
    noise = decay_envelope(noise, noise_decay)

    # Combine sawtooth and white noise and normalise it
    sig = saw * saw_vol + noise * noise_vol
    sig = sig / np.max(np.abs(sig))

    # Apply filters differently for vowels and consonants
    if letter in "aieuo":
        filtered_sig = synth_vowel(sig, letter)
    else:
        filtered_sig = synth_consonant(sig, letter, bandpass_order)

    # Save combined source signal and filtered signal
    save_signal(sig, "source_sig.wav")
    save_signal(filtered_sig, "filtered_sig.wav")

    # Graph combined source signal and filtered signal
    fig, axs = plt.subplots(2)
    fig.suptitle("Source signal and filtered signal")
    axs[0].plot(np.arange(len(sig)) / fs, sig)
    axs[1].plot(np.arange(len(filtered_sig)) / fs, filtered_sig)
    plt.show()