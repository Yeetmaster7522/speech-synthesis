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

def adsr_envelope(noise, a, s, r, a_time, d_time, s_time, r_time):
    """
    Shapes given noise with ADSR envelope

    a: attack modifier
    s: sustain level
    r: release modifier

    -inf < a < inf
    0 < s < 1
    -inf < r < inf

    attack, sustain, release != 0

    Desmos equations
        attack: y=\frac{1-e^{ax}}{1-e^{a}}\left\{0\le x\le1\right\}
        decay: y=e^{\ln\left(s\right)x}\left\{0\le x\le1\right\}
        sustain: y=s\left\{0\le x\le1\right\}
        release: y=s\left(\frac{e^{rx}-e^{r}}{1-e^{r}}\right)\left\{0\le x\le1\right\}
    """
    if a_time + d_time + s_time + r_time > 1:
        raise ValueError("The sum of a_time, d_time, s_time, and r_time cannot be greater than the length of the noise.")

    attack_samples = int(a_time * fs)
    decay_samples = int(d_time * fs)
    sustain_samples = int(s_time * fs)
    release_samples = int(r_time * fs)

    attack_t = np.linspace(0, 1, attack_samples)
    decay_t = np.linspace(0, 1, decay_samples)
    sustain_t = np.linspace(0, 1, sustain_samples)
    release_t = np.linspace(0, 1, release_samples)
    
    # Attack
    attack_stage = (1 - np.exp(a * attack_t)) / (1 - np.exp(a))

    # Decay
    decay_stage = np.exp(np.log(s) * decay_t)
    
    # Sustain
    sustain_stage = s * np.ones(len(sustain_t))
    
    # Release
    release_stage = s * ( (np.exp(r * release_t) - np.exp(r)) / (1 - np.exp(r)) )

    envelope = np.concat([
        attack_stage,
        decay_stage,
        sustain_stage,
        release_stage
    ])

    return noise * envelope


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

def place_transient(transient, duration, start_time):
    total_samples = int(duration * fs)
    start_sample = int(start_time * fs)

    output = np.zeros(total_samples)

    end_sample = min(
        start_sample + len(transient),
        total_samples
    )

    output[start_sample:end_sample] = transient[:end_sample - start_sample]

    return output

if __name__ == "__main__":
    # Config
    duration = 1.0
    transient_duration = 0.01
    fundamental = 210
    bandpass_order = 5
    
    saw_vol = 1.0
    noise_vol = 0.0
    sawt_vol = 0.0
    noiset_vol = 0.0

    # saw_decay = 0
    # noise_decay = 0
    a = -3
    s = 0.4
    r = -5

    a_t = 0.01
    d_t = 0.2
    s_t = 0.5
    r_t = 0.29
    
    letter = "a"

    # Generate sawtooth and apply shaping
    saw = gen_sawtooth(fundamental, duration)
    # saw = decay_envelope(saw, saw_decay)
    saw = adsr_envelope(saw, a, s, r, a_t, d_t, s_t, r_t)

    # Generate white noise and apply shaping
    noise = gen_noise(duration)
    # noise = decay_envelope(noise, noise_decay)
    noise = adsr_envelope(noise, a, s, r, a_t, d_t, s_t, r_t)

    # Generate transients using either sawtooth or white noise
    saw_transient = gen_sawtooth(fundamental, transient_duration)
    noise_transient = gen_noise(transient_duration)

    saw_transient = place_transient(saw_transient, duration, 0.1)
    noise_transient = place_transient(noise_transient, duration, 0.1)

    # Combine sawtooth, white noise, and transients and normalise it
    sig = saw * saw_vol + noise * noise_vol + saw_transient * sawt_vol + noise_transient * noiset_vol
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