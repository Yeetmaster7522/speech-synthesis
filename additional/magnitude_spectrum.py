import soundfile as sf
import numpy as np
import matplotlib.pyplot as plt

def plot_spectrum(frequencies, magnitude_spectrum):
    plt.figure()
    plt.plot(frequencies, magnitude_spectrum)

    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    
    plt.show()

def main(path):
    signal, sample_rate = sf.read(path)
    print(f"Sampling rate: {sample_rate}")

    magnitude_spectrum = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(signal.shape[0], 1 / sample_rate)

    plot_spectrum(frequencies, magnitude_spectrum)

if __name__ == "__main__":
    main("filtered_sig.wav")