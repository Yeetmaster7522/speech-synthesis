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
    |-> Combine multiple signals to get more nuance
    |-> Source signals can have different delay values e.g. saw with 0s delay and white noise with 0.1s delay
"""

import json
import numpy as np
from scipy.io import wavfile as wf
from scipy import signal
import matplotlib.pyplot as plt

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import fundamental as fund

# load formants.json
with open("formant_synthesis/phenomes_config.json", "r") as f:
    formants = json.load(f)

# samples per second
fs = 44100

def synth_sound(noise, sound, order):
    """
    Applies iirpeak and bandpass filters onto given noise to produce consonants and vowels
    """

    wave = noise

    for low, high in formants[sound]["bandpass"]:
        sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
        wave = signal.sosfilt(sos, source_sig)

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
    print("Generating sawtooth...")
    saw = fund.gen_sawtooth(
        config["fundamental"], 
        fs,
        config["saw_duration"]
    )
    
    print("Shaping sawtooth...")
    saw = fund.adsr_envelope(
        saw, 
        config["saw_a"], 
        config["saw_s"], 
        config["saw_r"],
        config["saw_a_t"] * config["saw_duration"], 
        config["saw_d_t"] * config["saw_duration"], 
        config["saw_s_t"] * config["saw_duration"], 
        config["saw_r_t"] * config["saw_duration"],
        fs
    )

    print("Placing sawtooth...")
    saw = place_sound(
        saw,
        config["duration"],
        config["saw_delay"]
    )

    # Generate white noise and apply shaping
    print("Generating white noise...")
    noise = fund.gen_noise(fs, config["noise_duration"])

    print("Shaping white noise...")
    noise = fund.adsr_envelope(
        noise, 
        config["noise_a"], 
        config["noise_s"], 
        config["noise_r"], 
        config["noise_a_t"] * config["noise_duration"], 
        config["noise_d_t"] * config["noise_duration"], 
        config["noise_s_t"] * config["noise_duration"], 
        config["noise_r_t"] * config["noise_duration"],
        fs
    )

    print("Placing white noise...")
    noise = place_sound(
        noise,
        config["duration"],
        config["noise_delay"]
    )

    # Generate transients using either sawtooth or white noise
    print("Generating sawtooth transient...")
    saw_transient = fund.gen_sawtooth(
        config["fundamental"], 
        fs,
        config["transient_duration"]
    )
    print("Generating white noise transient...")
    noise_transient = fund.gen_noise(fs,config["transient_duration"])

    # Apply shaping to transients
    print("Shaping sawtooth transient...")
    saw_transient = fund.adsr_envelope(
        saw_transient,
        config["transient_a"],
        config["transient_s"],
        config["transient_r"],
        config["transient_a_t"] * config["transient_duration"],
        config["transient_d_t"] * config["transient_duration"],
        config["transient_s_t"] * config["transient_duration"],
        config["transient_r_t"] * config["transient_duration"],
        fs
    )
    print("Shaping white noise transient...")
    noise_transient = fund.adsr_envelope(
        noise_transient,
        config["transient_a"],
        config["transient_s"],
        config["transient_r"],
        config["transient_a_t"] * config["transient_duration"],
        config["transient_d_t"] * config["transient_duration"],
        config["transient_s_t"] * config["transient_duration"],
        config["transient_r_t"] * config["transient_duration"],
        fs
    )

    print("Placing sawtooth transient...")
    saw_transient = place_sound(
        saw_transient, 
        config["duration"], 
        config["transient_delay"]
    )
    print("Placing white noise transient...")
    noise_transient = place_sound(
        noise_transient, 
        config["duration"], 
        config["transient_delay"]
    )

    # Combine sawtooth, white noise, and transients and normalise it
    print("Combining signals...")
    source_sig = saw * config["saw_vol"] + noise * config["noise_vol"] + saw_transient * config["sawt_vol"] + noise_transient * config["noiset_vol"]
    print("Normalising output...")
    source_sig = source_sig / np.max(np.abs(source_sig))

    # Apply filter to produce vowels and consonants
    print("Applying filters...")
    filtered_sig = synth_sound(
        source_sig, 
        config["sound"], 
        config["bandpass_order"]
    )

    # Save signals
    # save_signal(source_sig, "source_sig.wav")
    save_signal(filtered_sig, "tests/filtered_sig.wav")
    print("Sound saved.")

    if config["show_graph"]:
        # Graph combined source signal and filtered signal
        fig, axs = plt.subplots(2)
        fig.suptitle("Source signal and filtered signal")
        axs[0].plot(np.arange(len(source_sig)) / fs, source_sig)
        axs[1].plot(np.arange(len(filtered_sig)) / fs, filtered_sig)
        plt.show()