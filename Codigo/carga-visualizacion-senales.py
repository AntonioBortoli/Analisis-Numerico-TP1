import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal

# ─── 1. CARGAR LAS SEÑALES ───────────────────────────────────────────────────

fs1, data1 = wavfile.read("sirena_1.wav") 
fs2, data2 = wavfile.read("sirena_2.wav") 

# Si son estéreo, tomar solo un canal
if data1.ndim > 1: 
    data1 = data1[:, 0]
if data2.ndim > 1:
    data2 = data2[:, 0]

# Normalizar a float entre -1 y 1
data1 = data1.astype(np.float64) / np.max(np.abs(data1))
data2 = data2.astype(np.float64) / np.max(np.abs(data2))

# Imprimir información básica de las señales
print(f"Sirena 1 → Fs: {fs1} Hz | Duración: {len(data1)/fs1:.2f} s | Muestras: {len(data1)}") 
print(f"Sirena 2 → Fs: {fs2} Hz | Duración: {len(data2)/fs2:.2f} s | Muestras: {len(data2)}")

# ─── 2. GRAFICAR EN DOMINIO DEL TIEMPO ───────────────────────────────────────

# Crear vectores de tiempo para cada señal
t1 = np.linspace(0, len(data1)/fs1, len(data1))
t2 = np.linspace(0, len(data2)/fs2, len(data2))

# Graficar ambas señales en el dominio del tiempo
fig, axes = plt.subplots(2, 1, figsize=(12, 6))


axes[0].plot(t1, data1, color='steelblue', linewidth=0.5)
axes[0].set_title("Sirena 1 - Dominio del tiempo")
axes[0].set_xlabel("Tiempo [s]")
axes[0].set_ylabel("Amplitud normalizada")
axes[0].grid(True)

axes[1].plot(t2, data2, color='darkorange', linewidth=0.5)
axes[1].set_title("Sirena 2 - Dominio del tiempo")
axes[1].set_xlabel("Tiempo [s]")
axes[1].set_ylabel("Amplitud normalizada")
axes[1].grid(True)

# Ajustar layout y mostrar la figura
plt.tight_layout()
plt.savefig("dominio_tiempo.png", dpi=150)
plt.show()

# ─── 3. CALCULAR SNR ─────────────────────────────────────────────────────────
# El SNR se calcula comparando la potencia de la señal en la banda de interés (donde se espera la sirena) con la potencia del ruido fuera de esa banda

def calcular_snr(data, fs, f_low=500, f_high=2500):
    """
    Estima el SNR comparando la potencia en la banda de la sirena
    con la potencia fuera de esa banda (ruido).
    """
    freqs, psd = signal.welch(data, fs, nperseg=1024) # Estimación de la densidad espectral de potencia usando Welch

    banda_sirena = (freqs >= f_low) & (freqs <= f_high) # Banda de interés para la sirena
    banda_ruido  = ~banda_sirena # Banda de ruido

    P_signal = np.sum(psd[banda_sirena]) # Potencia de la señal en la banda de la sirena
    P_noise  = np.sum(psd[banda_ruido]) # Potencia del ruido fuera de la banda de la sirena

    snr_db = 10 * np.log10(P_signal / P_noise) # SNR en decibelios
    return snr_db

# Calcular y mostrar el SNR para ambas señales
snr1 = calcular_snr(data1, fs1)
snr2 = calcular_snr(data2, fs2)

print(f"\nSNR Sirena 1: {snr1:.2f} dB")
print(f"SNR Sirena 2: {snr2:.2f} dB")

# Evaluar si el SNR es bajo o aceptable
if snr1 < 10 or snr2 < 10:
    print("→ SNR bajo: se recomienda aplicar filtro pasa-banda antes del análisis.")
else:
    print("→ SNR aceptable, pero un filtro pasa-banda igual puede mejorar resultados.")