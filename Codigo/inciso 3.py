import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

# 1. Cargar el audio
fs, data = wavfile.read('sirena_2.wav')

# Si la señal llega a ser estéreo, nos quedamos con un solo canal
if data.ndim > 1:
    data = data[:, 0]

N_total = len(data)

# --- FFT Ventana Larga (Toda la señal) ---
fft_larga = np.fft.fft(data)
freqs_larga = np.fft.fftfreq(N_total, 1/fs)

# Tomamos solo la parte positiva del espectro
mitad_larga = N_total // 2
freqs_larga_pos = freqs_larga[:mitad_larga]
mag_larga = np.abs(fft_larga[:mitad_larga])

# --- FFT Ventana Corta (0.5 segundos) ---
ventana_seg = 0.5
N_corta = int(ventana_seg * fs)

# Tomamos un segmento de 0.5s (por ejemplo, a la mitad del audio)
inicio = N_total // 2
segmento = data[inicio : inicio + N_corta]

fft_corta = np.fft.fft(segmento)
freqs_corta = np.fft.fftfreq(N_corta, 1/fs)

mitad_corta = N_corta // 2
freqs_corta_pos = freqs_corta[:mitad_corta]
mag_corta = np.abs(fft_corta[:mitad_corta])

# --- Gráficos ---
plt.figure(figsize=(12, 6))

# Subplot 1: Ventana Larga
plt.subplot(1, 2, 1)
plt.plot(freqs_larga_pos, mag_larga, color='blue')
plt.title('FFT - Ventana Larga (Toda la señal)')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Magnitud')
plt.xlim(0, 2000) # Ajustá este límite según dónde caiga tu fundamental
plt.grid(True)

# Subplot 2: Ventana Corta
plt.subplot(1, 2, 2)
plt.plot(freqs_corta_pos, mag_corta, color='red')
plt.title('FFT - Ventana Corta (0.5s)')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Magnitud')
plt.xlim(0, 2000)
plt.grid(True)

plt.tight_layout()
plt.show()