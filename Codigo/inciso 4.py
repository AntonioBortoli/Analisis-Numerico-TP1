import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import spectrogram
from scipy.io import wavfile

# 1. Cargar el audio
fs, data = wavfile.read('sirena_2.wav')
if data.ndim > 1:
    data = data[:, 0]

# 2. Parámetros del Espectrograma (Ajuste fino)
# Una ventana de 4096 muestras a 44100Hz da ~0.09s de resolución temporal y ~10.7Hz de resolución frecuencial.
nperseg = 4096
noverlap = int(nperseg * 0.85)  # 85% de solapamiento para que la imagen y el rastreo sean muy fluidos

# Calcular la STFT
f, t, Sxx = spectrogram(data, fs, nperseg=nperseg, noverlap=noverlap)

# 3. Filtrar el rango de frecuencias de interés
# Las sirenas suelen estar entre 400 Hz y 1500 Hz. Acotamos la búsqueda para evitar ruido.
idx_banda = np.where((f >= 400) & (f <= 1500))[0]
f_zoom = f[idx_banda]
Sxx_zoom = Sxx[idx_banda, :]

# 4. Rastreo de la frecuencia fundamental
# Buscamos el índice de la máxima amplitud para cada columna de tiempo
indices_maximos = np.argmax(Sxx_zoom, axis=0)
frecuencias_fundamentales = f_zoom[indices_maximos]

# --- Gráfico ---
plt.figure(figsize=(12, 6))

# Espectrograma de fondo
plt.pcolormesh(t, f_zoom, 10 * np.log10(Sxx_zoom), shading='gouraud', cmap='viridis')

# Línea de rastreo superpuesta
plt.plot(t, frecuencias_fundamentales, color='red', linewidth=1.5, label='Frecuencia Fundamental Rastreada')

plt.title('Espectrograma Sirena 2 - Rastreo de Frecuencia')
plt.ylabel('Frecuencia [Hz]')
plt.xlabel('Tiempo [s]')
plt.colorbar(label='Densidad Espectral de Potencia [dB/Hz]')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()



# --- 5. Cálculo Automático de Velocidad (Efecto Doppler) ---

# Descartamos el tercio del medio donde ocurre la transición brusca
tercio = len(frecuencias_fundamentales) // 3

# Promedio de la frecuencia aparente de acercamiento (f_A) - Primer tercio
f_A = np.mean(frecuencias_fundamentales[:tercio])

# Promedio de la frecuencia aparente de alejamiento (f_R) - Último tercio
f_R = np.mean(frecuencias_fundamentales[-tercio:])

# Velocidad del sonido en m/s (asumiendo 20°C)
c = 343.0

# Fórmula de Doppler simplificada para despejar velocidad de la fuente
v_ms = c * ((f_A - f_R) / (f_A + f_R))

# Conversión a km/h
v_kmh = v_ms * 3.6

print("-" * 40)
print("RESULTADOS DEL EFECTO DOPPLER")
print("-" * 40)
print(f"Frecuencia media de acercamiento (f_A): {f_A:.2f} Hz")
print(f"Frecuencia media de alejamiento (f_R):  {f_R:.2f} Hz")
print(f"Velocidad calculada de la ambulancia:   {v_ms:.2f} m/s")
print(f"Velocidad final en km/h:                {v_kmh:.2f} km/h")
print("-" * 40)

# --- Inciso 5: Cálculo del instante de cruce ---

# 1. Calculamos la frecuencia real de emisión (el punto medio exacto)
f_medio = (f_A + f_R) / 2

# 2. Para evitar que detecte cruces falsos por la oscilación en los extremos,
# acotamos la búsqueda al tercio central del audio donde ocurre la caída fuerte.
inicio_centro = tercio
fin_centro = 2 * tercio

frecuencias_centro = frecuencias_fundamentales[inicio_centro:fin_centro]
tiempos_centro = t[inicio_centro:fin_centro]

# 3. Buscamos el instante donde la frecuencia está más cerca del 'f_medio'
indice_cruce = np.argmin(np.abs(frecuencias_centro - f_medio))
tiempo_cruce = tiempos_centro[indice_cruce]




print("-" * 40)
print("INCISO 5: MOMENTO DEL CRUCE")
print("-" * 40)
print(f"Frecuencia media (f_E): {f_medio:.2f} Hz")
print(f"La ambulancia pasa frente al micrófono en t = {tiempo_cruce:.2f} segundos")
print("-" * 40)

# Visual
plt.axvline(x=tiempo_cruce, color='white', linestyle='--', label='Cruce de ambulancia')

plt.show()