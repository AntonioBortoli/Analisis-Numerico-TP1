import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal
from scipy.io.wavfile import write

# ─── CARGAR (mismo código de antes) ──────────────────────────────────────────

fs1, data1 = wavfile.read("sirena_1.wav")
fs2, data2 = wavfile.read("sirena_2.wav")

if data1.ndim > 1: data1 = data1[:, 0]
if data2.ndim > 1: data2 = data2[:, 0]

data1 = data1.astype(np.float64) / np.max(np.abs(data1))
data2 = data2.astype(np.float64) / np.max(np.abs(data2))

# ─── DISEÑO DEL FILTRO PASA-BANDA ────────────────────────────────────────────

f_low  = 700    # Hz - frecuencia de corte inferior
f_high = 2500   # Hz - frecuencia de corte superior
orden  = 5      # orden del filtro Butterworth

# Frecuencias normalizadas (divididas por Nyquist)
nyquist = fs1 / 2
Wn = [f_low / nyquist, f_high / nyquist]

# Diseño del filtro Butterworth pasa-banda
b, w = signal.butter(orden, Wn, btype='band')

# Respuesta en frecuencia del filtro
freq_response, h = signal.freqz(b, w, worN=8000, fs=fs1)

# ─── GRAFICAR RESPUESTA EN FRECUENCIA ────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(freq_response, 20 * np.log10(np.abs(h)), color='purple', linewidth=1.5)
ax.axvline(f_low,  color='red',   linestyle='--', label=f'Corte inferior: {f_low} Hz')
ax.axvline(f_high, color='green', linestyle='--', label=f'Corte superior: {f_high} Hz')
ax.set_xlim(0, 5000)
ax.set_ylim(-80, 5)
ax.set_xlabel("Frecuencia [Hz]")
ax.set_ylabel("Magnitud [dB]")
ax.set_title(f"Respuesta en frecuencia - Filtro Butterworth pasa-banda (orden {orden})")
ax.legend()
ax.grid(True)
plt.tight_layout()
plt.savefig("respuesta_filtro.png", dpi=150)
plt.show()

# ─── APLICAR FILTRO POR CONVOLUCIÓN ──────────────────────────────────────────

# filtfilt aplica el filtro dos veces (ida y vuelta) → fase cero, sin distorsión
data1_filt = signal.filtfilt(b, w, data1)
data2_filt = signal.filtfilt(b, w, data2)

# ─── COMPARAR ANTES Y DESPUÉS DEL FILTRO ─────────────────────────────────────

def plot_comparacion(original, filtrada, fs, titulo, color):
    t = np.linspace(0, len(original)/fs, len(original))
    fig, axes = plt.subplots(2, 2, figsize=(14, 6))
    fig.suptitle(titulo, fontsize=13)

    # Tiempo - original
    axes[0, 0].plot(t, original, color='gray', linewidth=0.4)
    axes[0, 0].set_title("Señal original")
    axes[0, 0].set_xlabel("Tiempo [s]"); axes[0, 0].set_ylabel("Amplitud")
    axes[0, 0].grid(True)

    # Tiempo - filtrada
    axes[0, 1].plot(t, filtrada, color=color, linewidth=0.4)
    axes[0, 1].set_title("Señal filtrada")
    axes[0, 1].set_xlabel("Tiempo [s]"); axes[0, 1].set_ylabel("Amplitud")
    axes[0, 1].grid(True)

    # Espectro - original
    N = len(original)
    freqs = np.fft.rfftfreq(N, 1/fs)
    fft_orig = np.abs(np.fft.rfft(original)) / N
    fft_filt = np.abs(np.fft.rfft(filtrada)) / N

    axes[1, 0].plot(freqs, 20*np.log10(fft_orig + 1e-12), color='gray', linewidth=0.6)
    axes[1, 0].axvline(f_low,  color='red',   linestyle='--', alpha=0.7)
    axes[1, 0].axvline(f_high, color='green', linestyle='--', alpha=0.7)
    axes[1, 0].set_xlim(0, 5000); axes[1, 0].set_ylim(-80, 0)
    axes[1, 0].set_title("Espectro original"); axes[1, 0].set_xlabel("Frecuencia [Hz]")
    axes[1, 0].set_ylabel("Magnitud [dB]"); axes[1, 0].grid(True)

    axes[1, 1].plot(freqs, 20*np.log10(fft_filt + 1e-12), color=color, linewidth=0.6)
    axes[1, 1].axvline(f_low,  color='red',   linestyle='--', alpha=0.7, label=f'{f_low} Hz')
    axes[1, 1].axvline(f_high, color='green', linestyle='--', alpha=0.7, label=f'{f_high} Hz')
    axes[1, 1].set_xlim(0, 5000); axes[1, 1].set_ylim(-80, 0)
    axes[1, 1].set_title("Espectro filtrado"); axes[1, 1].set_xlabel("Frecuencia [Hz]")
    axes[1, 1].set_ylabel("Magnitud [dB]"); axes[1, 1].legend(); axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(f"comparacion_{titulo[:7]}.png", dpi=150)
    plt.show()

plot_comparacion(data1, data1_filt, fs1, "Sirena_1", "steelblue")
plot_comparacion(data2, data2_filt, fs2, "Sirena_2", "darkorange")

# ─── SNR POST-FILTRADO ────────────────────────────────────────────────────────

def calcular_snr(data, fs, f_low=700, f_high=2500):
    freqs, psd = signal.welch(data, fs, nperseg=1024)
    banda_sirena = (freqs >= f_low) & (freqs <= f_high)
    P_signal = np.sum(psd[banda_sirena])
    P_noise  = np.sum(psd[~banda_sirena])
    return 10 * np.log10(P_signal / P_noise)

snr1_post = calcular_snr(data1_filt, fs1)
snr2_post = calcular_snr(data2_filt, fs2)

print(f"SNR Sirena 1 → antes: 9.87 dB  |  después: {snr1_post:.2f} dB")
print(f"SNR Sirena 2 → antes: 9.15 dB  |  después: {snr2_post:.2f} dB")

# ─── GUARDAR SEÑALES FILTRADAS (para usar en pasos siguientes) ────────────────

write("sirena_1_filtrada.wav", fs1, (data1_filt * 32767).astype(np.int16))
write("sirena_2_filtrada.wav", fs2, (data2_filt * 32767).astype(np.int16))
print("\nSeñales filtradas guardadas como .wav ✓")