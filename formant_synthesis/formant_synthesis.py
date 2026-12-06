"""
Source signal
    |-> saw
    |-> sine
    |-> square
    |-> triangle
    |-> white noise
Filters
    |-> Apply filters on the source signal to make it sound like a vowel or consonant
    |-> Components
        |-> iirpeak
        |-> bandpass
ADSR envelope
    |-> Shape amplitude of filtered signal to replicate how sound evolves over time
Combination
    |-> Combine multiple source signals to get more nuance
    |-> Source signals can have different delay values e.g. saw with 0s delay and white noisse with 0.1s delay
"""

import json
import numpy as np
from scipy.io import wavfile as wf
from scipy import signal
import matplotlib.pyplot as plt

# load formants.json
with open("formant_synthesis/phenomes_config.json", "r") as f:
    formants = json.load(f)

# samples per second
fs = 44100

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

    attack_samples = int(a_time * fs)
    decay_samples = int(d_time * fs)
    sustain_samples = int(s_time * fs)
    release_samples = int(r_time * fs)

    shape_diff = abs(len(noise) - (attack_samples + decay_samples + sustain_samples + release_samples))

    if 0 < shape_diff and shape_diff < 5:
        print(f"Shape and noise are different sizes. Adding {shape_diff} sample(s) to the release stage.")
        release_samples += shape_diff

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

def synth_sound(noise, sound, order):
    """
    Applies iirpeak and bandpass filters onto given noise to produce consonants and vowels
    """

    wave = noise

    for low, high in formants[sound]["bandpass"]:
        wave = butter_bandpass(noise, order, low, high)

    iir_outputs = []

    # filter for each vowel formant
    # bandwidth determines how wide the formant is
    for freq, bandwidth in formants[sound]["iirpeak"]:
        # get Q
        Q = freq / bandwidth

        # get numerator coefficients and denominator coefficients
        # create resonant bandpass filter centred at freq and bandwidths
        b, a = signal.iirpeak(freq, Q, fs=fs)
        
        # apply filter
        y = signal.lfilter(b, a, wave)
        iir_outputs.append(y)

    # combine individual formants
    return np.sum(iir_outputs, axis=0) if len(iir_outputs) > 0 else wave

def save_signal(sig, fp):
    """
    Saves signal to wavfile
    """
    
    data = np.int16(sig * 32767)
    wf.write(fp, fs, data)

def place_sound(sound, duration, start_time):
    total_samples = int(duration * fs)
    start_sample = int(start_time * fs)

    output = np.zeros(total_samples)

    end_sample = min(
        start_sample + len(sound),
        total_samples
    )

    output[start_sample:end_sample] = sound[:end_sample - start_sample]

    return output

if __name__ == "__main__":
    # Config
    with open("formant_synthesis/setup.json") as f:
        config = json.load(f)

    # Generate sawtooth and apply shaping
    saw = gen_sawtooth(
        config["fundamental"], 
        config["saw_duration"]
    )
    saw = adsr_envelope(
        saw, 
        config["saw_a"], 
        config["saw_s"], 
        config["saw_r"],
        config["saw_a_t"] * config["saw_duration"], 
        config["saw_d_t"] * config["saw_duration"], 
        config["saw_s_t"] * config["saw_duration"], 
        config["saw_r_t"] * config["saw_duration"]
    )
    saw = place_sound(
        saw,
        config["duration"],
        config["saw_delay"]
    )

    # Generate white noise and apply shaping
    noise = gen_noise(config["noise_duration"])
    noise = adsr_envelope(
        noise, 
        config["noise_a"], 
        config["noise_s"], 
        config["noise_r"], 
        config["noise_a_t"] * config["noise_duration"], 
        config["noise_d_t"] * config["noise_duration"], 
        config["noise_s_t"] * config["noise_duration"], 
        config["noise_r_t"] * config["noise_duration"]
    )
    noise = place_sound(
        noise,
        config["duration"],
        config["noise_delay"]
    )

    # Generate transients using either sawtooth or white noise
    saw_transient = gen_sawtooth(
        config["fundamental"], 
        config["transient_duration"]
    )
    noise_transient = gen_noise(config["transient_duration"])

    # Apply shaping to transients
    saw_transient = adsr_envelope(
        saw_transient,
        config["transient_a"],
        config["transient_s"],
        config["transient_r"],
        config["transient_a_t"] * config["transient_duration"],
        config["transient_d_t"] * config["transient_duration"],
        config["transient_s_t"] * config["transient_duration"],
        config["transient_r_t"] * config["transient_duration"]
    )
    noise_transient = adsr_envelope(
        noise_transient,
        config["transient_a"],
        config["transient_s"],
        config["transient_r"],
        config["transient_a_t"] * config["transient_duration"],
        config["transient_d_t"] * config["transient_duration"],
        config["transient_s_t"] * config["transient_duration"],
        config["transient_r_t"] * config["transient_duration"]
    )

    saw_transient = place_sound(
        saw_transient, 
        config["duration"], 
        config["transient_delay"]
    )
    noise_transient = place_sound(
        noise_transient, 
        config["duration"], 
        config["transient_delay"]
    )

    # Combine sawtooth, white noise, and transients and normalise it
    sig = saw * config["saw_vol"] + noise * config["noise_vol"] + saw_transient * config["sawt_vol"] + noise_transient * config["noiset_vol"]
    sig = sig / np.max(np.abs(sig))

    # Apply filter to produce vowels and consonants
    filtered_sig = synth_sound(
        sig, 
        config["sound"], 
        config["bandpass_order"]
    )

    # Save filtered signal
    save_signal(filtered_sig, "filtered_sig.wav")
    print("Sound saved.")

    if config["show_graph"]:
        # Graph combined source signal and filtered signal
        fig, axs = plt.subplots(2)
        fig.suptitle("Source signal and filtered signal")
        axs[0].plot(np.arange(len(sig)) / fs, sig)
        axs[1].plot(np.arange(len(filtered_sig)) / fs, filtered_sig)
        plt.show()