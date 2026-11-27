#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 21:01:28 2026

@author: jeronimo
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as scps

##################
## ECG con ruido
##################
import scipy.io as sio

# para listar las variables que hay en el archivo
sio.whosmat('ECG_TP4.mat')
mat_struct = sio.loadmat('./ECG_TP4.mat')

ecg_one_lead = mat_struct['ecg_lead'].flatten()

hb_1 = mat_struct['heartbeat_pattern1']
hb_2 = mat_struct['heartbeat_pattern2']

# plt.figure()
# plt.plot(ecg_one_lead[5000:12000])

# plt.figure()
# plt.plot(hb_1)

# plt.figure()
# plt.plot(hb_2)

# ecg_one_lead = np.asarray(ecg_one_lead).squeeze()

ecg_one_inter = np.asarray(ecg_one_lead[5000:12000]).squeeze()

s = ecg_one_inter

detections = mat_struct['qrs_detections']

ecg_one_inter_detections = detections[6:14]
"""
N = np.size(ecg_one_lead)

detections = mat_struct['qrs_detections']

ecg_one_inter_detections = detections[6:14]

Q = len(ecg_one_inter_detections)

ni = ecg_one_inter_detections

n0 = 29

mi = ni - n0

S = []
for i in range(Q):
    S.append(ecg_one_inter_detections[i])

S = np.array(S)

S = S.flatten()

N = np.linspace(start=5000, stop=12000, num = (12000 - 5000 + 1))

import scipy as scp

b = scp.interpolate.CubicSpline(N,S)

x = np.array( s - b )

plt.plot(N,s)
plt.plot(N,x)
"""


m_200 = scps.medfilt(ecg_one_inter, 201)

m_600 = scps.medfilt(m_200, 601)

b_med = m_600

x_med = s - b_med

##############################################
import scipy.interpolate as inter

N = np.size(x_med)

detections = mat_struct['qrs_detections'].flatten()

ecg_one_inter_detections = detections[6:14]

start_win = detections - 60
stop_win = detections - 40

pq_hat = np.array( [np.mean( ecg_one_lead[a:b] ) for a,b in zip(start_win, stop_win) ])
pq_t_hat = np.array( [np.mean([a,b] ) for a,b in zip(start_win, stop_win) ])

b_inter = inter.CubicSpline(pq_t_hat, pq_hat)

tiempo = np.arange(0, np.size(ecg_one_lead))
linea_base_cs = b_inter(tiempo)

x_cs = ecg_one_lead - linea_base_cs



##################################################

#b_cs = scp.interpolate.CubicSpline(,S)

#x_cs = s - b_cs

plt.figure(figsize=(15, 5))

# Plot ECG signal

plt.plot(ecg_one_inter, color='black', label='ECG')

plt.plot(m_200, color='red', label='med 200')

plt.plot(m_600, color='blue', label='med 600')

plt.plot(tiempo[0:7001] ,x_cs[5000:12001] , color='green', label='ecg cs')

# Plot QRS detections as vertical dotted lines
for detection in ecg_one_inter_detections:
    plt.axvline(x=detection - 5000, color='red',
                linestyle=':', linewidth=1.5)

plt.xlabel('Sample')
plt.xticks(
    ticks=np.arange(0, 7001, 1000),
    labels=np.arange(5000, 12001, 1000)/1000
)
plt.ylabel('Amplitude')
plt.title('ECG signal with QRS detections')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()











