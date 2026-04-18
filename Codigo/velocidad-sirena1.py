import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy import signal

# ─── CARGAR SEÑAL FILTRADA ────────────────────────────────────────────────────

fs, data = wavfile.read("sirena_1_filtrada.wav")
data = data.astype(np.float64) / np.max(np.abs(data))
t = np.linspace(0, len(data)/fs, len(data))
duracion = len(data) / fs

print(f"Duración: {duracion:.2f} s | Fs: {fs} Hz")

# ─── 1. FFT GLOBAL (señal completa) ──────────────────────────────────────────

N = len(data)
freqs_global = np.fft.rfftfreq(N, 1/fs)
fft_global   = np.abs(np.fft.rfft(data)) / N

# Buscar pico principal
idx_pico = np.argmax(fft_global[(freqs_global >= 700) & (freqs_global <= 2500)])
banda = freqs_global[(freqs_global >= 700) & (freqs_global <= 2500)]
f_pico_global = banda[idx_pico]

print(f"\nFFT Global → frecuencia dominante: {f_pico_global:.1f} Hz")

# ─── 2. FFT EN VENTANAS DE 0.5 SEGUNDOS ──────────────────────────────────────

ventana_seg = 0.5
ventana_muestras = int(ventana_seg * fs)
paso = ventana_muestras  # sin solapamiento

frecuencias_pico = []
tiempos_ventana  = []

for inicio in range(0, N - ventana_muestras, paso):
    segmento = data[inicio : inicio + ventana_muestras]
    freqs_v  = np.fft.rfftfreq(ventana_muestras, 1/fs)
    fft_v    = np.abs(np.fft.rfft(segmento)) / ventana_muestras

    # Buscar pico dentro de la banda de la sirena
    banda_mask = (freqs_v >= 700) & (freqs_v <= 2500)
    if np.any(banda_mask):
        idx = np.argmax(fft_v[banda_mask])
        f_pico = freqs_v[banda_mask][idx]
        frecuencias_pico.append(f_pico)
        tiempos_ventana.append((inicio + ventana_muestras/2) / fs)

frecuencias_pico = np.array(frecuencias_pico)
tiempos_ventana  = np.array(tiempos_ventana)

print("\nFrecuencia dominante por ventana:")
for t_v, f_v in zip(tiempos_ventana, frecuencias_pico):
    print(f"  t = {t_v:.2f} s  →  f = {f_v:.1f} Hz")

# ─── 3. IDENTIFICAR f_acercando y f_alejando ─────────────────────────────────

# La frecuencia cae cuando la ambulancia pasa → separar primera y segunda mitad
mitad = len(frecuencias_pico) // 2
f_acercando = np.mean(frecuencias_pico[:mitad])
f_alejando  = np.mean(frecuencias_pico[mitad:])

print(f"\nFrecuencia promedio acercándose: {f_acercando:.1f} Hz")
print(f"Frecuencia promedio alejándose:  {f_alejando:.1f} Hz")

# ─── 4. CÁLCULO DE VELOCIDAD (Efecto Doppler) ────────────────────────────────

v_sonido = 343  # m/s (a ~20°C)

# f_obs = f0 * v / (v ∓ vs)  →  dividiendo ambas ecuaciones:
# f_ac / f_al = (v + vs) / (v - vs)  →  despejando vs:
r = f_acercando / f_alejando
v_fuente = v_sonido * (r - 1) / (r + 1)
v_fuente_kmh = v_fuente * 3.6

print(f"\n{'='*45}")
print(f"  Velocidad de la ambulancia (Sirena 1)")
print(f"  v = {v_fuente:.2f} m/s  =  {v_fuente_kmh:.1f} km/h")
print(f"{'='*45}")

# ─── 5. GRÁFICAS ──────────────────────────────────────────────────────────────

fig, axes = plt.subplots(3, 1, figsize=(13, 11))
fig.suptitle("Análisis espectral - Sirena 1", fontsize=14)

# --- Señal en el tiempo ---
axes[0].plot(t, data, color='steelblue', linewidth=0.4)
axes[0].set_title("Señal filtrada en el tiempo")
axes[0].set_xlabel("Tiempo [s]")
axes[0].set_ylabel("Amplitud")
axes[0].grid(True)

# --- FFT global ---
axes[1].plot(freqs_global, 20*np.log10(fft_global + 1e-12), color='steelblue', linewidth=0.7)
axes[1].axvline(f_pico_global, color='red', linestyle='--', label=f'Pico global: {f_pico_global:.1f} Hz')
axes[1].set_xlim(0, 4000)
axes[1].set_ylim(-80, 0)
axes[1].set_title("FFT global (señal completa)")
axes[1].set_xlabel("Frecuencia [Hz]")
axes[1].set_ylabel("Magnitud [dB]")
axes[1].legend()
axes[1].grid(True)

# --- Frecuencia pico por ventana ---
axes[2].plot(tiempos_ventana, frecuencias_pico, 'o-', color='darkorange',
             markersize=7, linewidth=1.5, label='f pico por ventana')
axes[2].axhline(f_acercando, color='green',  linestyle='--',
                label=f'Promedio acercándose: {f_acercando:.1f} Hz')
axes[2].axhline(f_alejando,  color='red',    linestyle='--',
                label=f'Promedio alejándose: {f_alejando:.1f} Hz')
axes[2].axhline((f_acercando+f_alejando)/2, color='purple', linestyle=':',
                label=f'f₀ estimada: {(f_acercando+f_alejando)/2:.1f} Hz')
axes[2].set_title("Frecuencia dominante por ventana de 0.5 s (efecto Doppler)")
axes[2].set_xlabel("Tiempo [s]")
axes[2].set_ylabel("Frecuencia [Hz]")
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.savefig("analisis_sirena1.png", dpi=150)
plt.show()