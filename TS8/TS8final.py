import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as sig
import scipy.io as sio


fs = 1000 
sio.whosmat('./ECG_TP4.mat')
mat_struct = sio.loadmat('./ECG_TP4.mat') 
ecg_one_lead = mat_struct['ecg_lead'].flatten()

#%% ###################################### Parte 3:Filtro Mediana #####################################

#Tomo muestras de los 5 a 12 segundos
ecg_one_inter = np.asarray(ecg_one_lead[5000:12000]).squeeze()

#señal medida
s = ecg_one_inter

#Filtro de mediana 1
b_200 = sig.medfilt(ecg_one_lead, 201)

#Filtro de mediana 2

b_hat = sig.medfilt(b_200, 601)

#la linea de base estimada, es el filtro de la señal filtrada
b_estim = b_hat

#Estimacion de ECG corregido
ecg_estim = ecg_one_lead - b_hat


#Graficos
t = np.arange(5000, 12000) / fs

# Grafico 1: ECG original, primera mediana y segunda mediana(estimador de linea de base)
plt.figure(figsize=(15, 5))
plt.plot(t, s, color='black', label='ECG original')
plt.plot(t, b_200[5000:12000], color='red', label='1ra mediana')
plt.plot(t, b_hat[5000:12000], color='blue', linewidth=2, label='2da mediana = b̂')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.title('Filtro de mediana')
plt.grid(True)
plt.legend()
plt.show()


# Grafico 2: ECG corregido (ecg_estim = ecg_one_lead - b_hat)
plt.figure(figsize=(15, 5))
plt.plot(t, s, color='black', label='ECG original')
plt.plot(t, ecg_estim[5000:12000], color='green', label='ECG corregido = ECG - b̂')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.title('ECG después de restar la línea de base')
plt.grid(True)
plt.legend()
plt.show()


# Si aplicara directamente el filtro de medianad e 600 muestras:
b_hat_directo = sig.medfilt(ecg_one_lead, 601)
ecg_estim2 = ecg_one_lead - b_hat_directo


# # Grafico 3: comparacion de ecg, con linea de base directa y la de cascada

# plt.figure(figsize=(15, 5))
# plt.plot(t, ecg_estim2[5000:12000], color='black', label='ecg_estim2')
# plt.plot(t, ecg_estim[5000:12000], color='green', label='ECG corregido = ECG - b̂')
# plt.xlabel('Tiempo [s]')
# plt.ylabel('Amplitud')
# plt.title('ECG después de restar la línea de base')
# plt.grid(True)
# plt.legend()
# plt.show()


# # Grafico 4: comparacion de linea de base directa
# plt.figure(figsize=(15, 5))
# plt.plot(t, b_hat[5000:12000], color='blue', linewidth=2, label='estimador de linae de base 1')
# plt.plot(t, b_hat_directo[5000:12000], color='red', linewidth=2, label='Estimador de linea de base 2')
# plt.xlabel('Tiempo [s]')
# plt.ylabel('Amplitud')
# plt.title('Filtro de mediana')
# plt.grid(True)
# plt.legend()
# plt.show()

#%%###################################### Parte 2: Cubic Spline ######################################

import scipy.interpolate as inter

#Pico R detectado
detections = mat_struct['qrs_detections'].flatten()

# Ventana de 20 muestras, empieza 60 muestras antes del latido y termina 40 muestras antes de cada latido, aproximacion del segmento PQ
start_win = detections - 60
stop_win = detections - 40

### Valor en amplitud de la señal en cada latido (promedio de la ventana) y timepos (centro de la ventana)
pq_hat = np.array( [np.mean( ecg_one_lead[a:b] ) for a,b in zip(start_win, stop_win) ])
pq_t_hat = np.array( [np.mean([a,b] ) for a,b in zip(start_win, stop_win) ])

# aproximacion de b, con cubic spline
b_inter = inter.CubicSpline(pq_t_hat, pq_hat)

#### Se evalua en todas las muestras con nuestra fs para estimar linea de base
tiempos = np.arange(0, np.size(ecg_one_lead))
linea_base_cs = b_inter(tiempos)

# estimacion de ECG filtrado
x_cs = ecg_one_lead - linea_base_cs


# Graficos
# Grafico 1: ECG original, Nudos de segmentos PQ y líneas de base (spline vs mediana)
plt.figure(figsize=(15, 5))
plt.plot(t, s, color='black', label='ECG original')
plt.plot(t, b_hat[5000:12000], color='blue', label='b̂ mediana')
plt.plot(t, linea_base_cs[5000:12000], color='red', linewidth=2, label='b̂ (spline cubico)')
plt.plot(pq_t_hat[6:14]/fs, pq_hat[6:14], 'o', color='orange', markersize=8, label=' Nudos de segmentos PQ ')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.title('Estimación de la línea de base')
plt.grid(True)
plt.legend()
plt.show()


# resta comparativa: mediana - spline cubico
resta = linea_base_cs - b_hat
plt.figure(figsize=(15, 5))
plt.plot(t, resta[5000:12000], color='blue', label='Amplitud de la diferencia')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.title('b̂2 (spline cubico) - b̂ (mediana)')
plt.grid(True)
plt.legend()
plt.show()

# Grafico 2: ECG corregido con cada método
plt.figure(figsize=(15, 5))
plt.plot(t, s, color='black', label='ECG original')
plt.plot(t, ecg_estim[5000:12000], color='blue', label='ECG corregido (mediana)')
plt.plot(t, x_cs[5000:12000], color='green', label='ECG corregido (spline)')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.title('Estimación de ECG filtrado')
plt.grid(True)
plt.legend()
plt.show()

#%% ###################################### Parte 3: Filtro Adaptado #####################################

#carga del patron desde la matriz
patron = mat_struct['qrs_pattern1'].flatten()

#Resta de media al patron, para que el filtro responda a la forma y no al nivel medio de la señal
patron = mat_struct['qrs_pattern1'].flatten()
media_patron = np.mean(patron)
patron = patron - media_patron

#largo total del ecg
N = len(ecg_one_lead)

# Filtro adaptado sobre el ECG corregido con mediana
x_mfilt_med = sig.correlate(ecg_estim, patron, mode='full', method='fft')/N



###################################### grafico de patron
pos_max = np.argmax(patron) # Posicion del max. del patron R

plt.figure(figsize=(10, 4))
plt.plot(patron, color='black', label='Patrón de QRS')
plt.plot(pos_max, patron[pos_max], 'o', color='red', markersize=4, label='Máximo (R)')
plt.xlabel('Muestra del patrón')
plt.ylabel('Amplitud')
plt.title('Patrón de QRS provisto')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print('Cantidad de muestras del patrón (L)=', len(patron))
print('Duración del patrón [ms]:', 1000 * len(patron) / fs)
print('Posición del máximo:', pos_max)
retardo = len(patron) - 1 - np.argmax(patron)
print('Retardo(Muestras entre el máximo y la última):', retardo)

######################################

# Determino el retardo con: la ubicacion del maximo del patron Y la longitud L: Retardo = L - 1 - posición de R de patron.
# entonces me da cuantas muestras hay entre el maximo y la ultima muestra


###################################### grafico de filtro adaptado sobre Señal filtrada con Mediana sin retardo restado
plt.figure(figsize=(15, 5))
plt.plot(ecg_estim[5000:12000], color='black', label='ECG Corregido (Mediana)')
plt.plot(tiempos[0:7001], x_mfilt_med[5000:12001], color='brown', label='Salida del filtro adaptado')


plt.xlabel('Tiempo [s]')
plt.xticks(ticks=np.arange(0, 7001, 1000), labels=np.arange(5000, 12001, 1000)/1000)
plt.ylabel('Amplitud')
plt.title('Filtro adaptado sobre Señal filtrada con Mediana') #########
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
######################################

###################################### grafico de filtro adaptado sobre Señal filtrada con Mediana con retardo restado
plt.figure(figsize=(15, 5))
plt.plot(ecg_estim[5000:12000], color='black', label='ECG Corregido (Mediana)')

# Salida del filtro sobre la señal con mediana, corrida 'retardo' muestras a la izquierda
plt.plot(tiempos[0:7001] - retardo, x_mfilt_med[5000:12001], color='brown', label='Salida del filtro adaptado')
plt.xlabel('Tiempo [s]')
plt.xticks(ticks=np.arange(0, 7001, 1000), labels=np.arange(5000, 12001, 1000)/1000)
plt.ylabel('Amplitud')
plt.title('Filtro adaptado sobre Señal filtrada con Mediana con retardo compensado') #########
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
######################################

#%% comparacion mediana con spline##################################################

# # Filtro adaptado sobre el ECG corregido con spline
# x_mfilt_cs = sig.correlate(x_cs, patron, mode='full', method='fft')/N


# plt.figure(figsize=(15, 5))
# # Salida del filtro sobre la señal con spline, corrida 'retardo' muestras a la izquierda
# plt.plot(tiempos[0:7001] - retardo, x_mfilt_cs[5000:12001], color='purple', label='mfilt cs')
# plt.plot(tiempos[0:7001] - retardo, x_mfilt_med[5000:12001], color='brown', label='mfilt med')
# plt.xlabel('Tiempo [s]')
# plt.xticks(ticks=np.arange(0, 7001, 1000), labels=np.arange(5000, 12001, 1000)/1000)
# plt.ylabel('Amplitud')
# plt.title('Salida del filtro adaptado: mediana vs spline')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.show()

# ##################################################

#%% Diseño de detector de picos R
#Salida del filtro adaptado compensado con retardo
x_alineado = x_mfilt_med[retardo : retardo + N]


#Umbral de amplitud. De no ser por los ectopicos, podria elegir algun valor mas alto, pero su presencia hacen que tomen el valor maximo y son mucho mas grandes qeu los maximos de latidos normales
umbral = 0.35 * np.max(x_alineado)

#Distancia minima entre latidos
dist_min = 350

#%% el detector usado en el intervalo de 5 a 12 s

#Picos del intervalo 
picos_int = sig.find_peaks(x_alineado[5000:12000], height=umbral, distance=dist_min)[0]

plt.figure(figsize=(15, 5))
plt.plot(t, ecg_estim[5000:12000], color='black', label='ECG corregido (mediana)')
plt.plot(t, x_alineado[5000:12000], color='brown', label='Salida del filtro adaptado (alineada)')
plt.axhline(umbral, color='gray', linestyle='--', label='Umbral')
plt.plot(t[picos_int], x_alineado[5000 + picos_int], 'x', color='green', markersize=7, label='Detecciones')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.title('Detecciones del filtro adaptado en el intervalo de 5 a 12 segundos')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print('Latidos detectados en el intervalo:', len(picos_int))
print('Tiempos [s]:', t[picos_int])
#%% METRICAS para el detector en todo el registro

#%% METRICAS para el detector en todo el registro

# Picos de la salida que superan el umbral y estan separados al menos dist_min muestras
detecciones_picos = sig.find_peaks(x_alineado, height=umbral, distance=dist_min)[0]

#Tolerancia: una deteccion propia es acierto si esta a 50 ms (50 muestras) o menos de un latido de referencia
tol = 0.05 * fs

#VP y FN: reviso cada latido de referencia, uno por uno
VP = 0
FN = 0
for ref in detections:
    #Distancia de este latido de referencia a cada una de mis detecciones
    distancias = np.abs(detecciones_picos - ref)
    if np.min(distancias) <= tol:
        VP = VP + 1
    else:
        FN = FN + 1

#FP: reviso cada deteccion mia, una por una
FP = 0
for pico in detecciones_picos:
    distancias = np.abs(detections - pico)
    if np.min(distancias) > tol:
        FP = FP + 1

Se = VP / (VP + FN)
PPV = VP / (VP + FP)

print('Latidos de referencia:', len(detections), ' Detecciones propias:', len(detecciones_picos))
print('VP =', VP, ' FP =', FP, ' FN =', FN)
print('Sensibilidad =', Se, ' PPV =', PPV)

#%% PRUEBAS VARIANDO Estudio de parámetros: qué pasa si cambio el umbral, la distancia mínima o la tolerancia
#%% Estudio de parámetros: qué pasa si cambio el umbral, la distancia mínima o la tolerancia

#Cada caso: [fracción del máximo para el umbral, distancia mínima en muestras, tolerancia en ms]
#Se cambia un parámetro por vez, los otros dos quedan en el valor base (0.35, 350, 50)
casos = [
    #Caso base
    [0.35, 350, 50],
    #Variando el umbral
    [0.10, 350, 50], [0.30, 350, 50], [0.50, 350, 50],
    #Variando la distancia mínima
    [0.35, 250, 50], [0.35, 400, 50],
    #Variando la tolerancia
    [0.35, 350, 1], [0.35, 350, 100],
]

for caso in casos:
    umbral_c = caso[0] * np.max(x_alineado)
    dist_c = caso[1]
    tol_c = caso[2] * fs / 1000    # de ms a muestras

    detecciones_c = sig.find_peaks(x_alineado, height=umbral_c, distance=dist_c)[0]

    #VP y FN: reviso cada latido de referencia
    VP_c = 0
    FN_c = 0
    for ref in detections:
        distancias = np.abs(detecciones_c - ref)
        if np.min(distancias) <= tol_c:
            VP_c = VP_c + 1
        else:
            FN_c = FN_c + 1

    #FP: reviso cada detección propia
    FP_c = 0
    for pico in detecciones_c:
        distancias = np.abs(detections - pico)
        if np.min(distancias) > tol_c:
            FP_c = FP_c + 1

    Se_c = VP_c / (VP_c + FN_c)
    PPV_c = VP_c / (VP_c + FP_c)

    print('umbral =', caso[0], '| dist_min =', caso[1], '| tol =', caso[2], 'ms')
    print('    VP =', VP_c, ' FP =', FP_c, ' FN =', FN_c, ' Se =', round(Se_c, 4), ' PPV =', round(PPV_c, 4))
    print()