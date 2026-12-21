import numpy as np
from scipy import signal

def gen_sawtooth(f, fs, t=1):
    """
    Generates a sawtooth wave for a duration of time.
    By default this is 1 second.

    Args:
        f: Fundamental frequency
        fs: Sampling rate
        t: Duration of the wave in seconds

    Returns:
        A sawtooth wave.
    """
    
    n = int(fs * t)
    time = np.arange(n) / fs

    return signal.sawtooth(2 * np.pi * f * time)

def gen_sine(f, fs, t=1):
    """
    Generates a sine wave for a duration of time.
    By default this is 1 second.

    Args:
        f: Fundamental frequency
        fs: Sampling rate
        t: Duration of the wave in seconds

    Returns:
        A sine wave.
    """
    
    n = int(fs * t)
    time = np.arange(n) / fs

    return np.sin(2 * np.pi * f * time)

def gen_square(f, fs, t=1):
    """
    Generates a square wave for a duration of time.
    By default this is 1 second.

    Args:
        f: Fundamental frequency
        fs: Sampling rate
        t: Duration of the wave in seconds

    Returns:
        A square wave.
    """
    
    n = int(fs * t)
    time = np.arange(n) / fs

    return signal.square(2 * np.pi * f * time)

def gen_triangle(f, fs, t=1):
    """
    Generates a triangle wave for a duration of time.
    By default this is 1 second.

    Args:
        f: Fundamental frequency
        fs: Sampling rate
        t: Duration of the wave in seconds
    
    Returns:
        A triangle wave.
    """

    n = int(fs * t)
    time = np.arange(n) / fs

    return signal.sawtooth(2 * np.pi * f * time, 0.5)

def gen_noise(fs, t=1):
    """
    Generates white noise for a duration of time.
    By default this is 1 second.

    Args:
        fs: Sampling rate
        t: Duration of the wave in seconds

    Returns:
        A white noise wave.
    """
    
    n = int(fs * t)
    burst = np.random.uniform(-1, 1, n)

    return burst

def adsr_envelope(noise, a, s, r, a_time, d_time, s_time, r_time, fs):
    """
    Shapes given noise with ADSR envelope.

    These equations can describe how the envelope shapes the sound.
        attack: y=\frac{1-e^{ax}}{1-e^{a}}\left\{0\le x\le1\right\}
        decay: y=e^{\ln\left(s\right)x}\left\{0\le x\le1\right\}
        sustain: y=s\left\{0\le x\le1\right\}
        release: y=s\left(\frac{e^{rx}-e^{r}}{1-e^{r}}\right)\left\{0\le x\le1\right\}
        
    Args:
        noise: Original sound
        a: Attack modifier
            Domain: -inf < a < inf
        s: Sustain level
            Domain: 0 < s < 1
        r: Release modifier
            Domain: -inf < r < inf
        a_time
        d_time
        s_time
        r_time
        fs: Sampling rate

    Returns:
        A noise with ADSR shaping.
    """

    attack_samples = int(a_time * fs)
    decay_samples = int(d_time * fs)
    sustain_samples = int(s_time * fs)
    release_samples = int(r_time * fs)

    shape_diff = abs(len(noise) - (attack_samples + decay_samples + sustain_samples + release_samples))

    if shape_diff > 0:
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