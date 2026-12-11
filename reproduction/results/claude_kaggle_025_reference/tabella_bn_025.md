Accuratezze in %, media ± deviazione standard sui seed. "Prima" = nessuna correzione dei concetti; "Dopo tutte" = tutti i concetti corretti con il valore vero (policy nodes_true). Sensibilità = quanto cambia la previsione di un figlio quando si fissa il padre (0 = lo ignora, 1 = cambia del tutto).

### asia
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 6,736 | 1,2,3,4,5 | 72.07 ± 1.87 | 84.80 ± 0.54 | +12.73 | 79.09 ± 0.72 | 91.81 ± 0.95 | 0.239 | 0.199 |
| MP compagna (pesi condivisi) | 6,590 | 1,2,3,4,5 | 71.86 ± 1.91 | 73.78 ± 2.32 | +1.92 | 72.88 ± 2.08 | 91.86 ± 1.01 | 0.017 | 0.014 |
| MP compagna (pesi separati) | 7,286 | 1,2,3,4,5 | 72.15 ± 2.12 | 77.59 ± 5.79 | +5.44 | 75.21 ± 3.72 | 91.87 ± 0.96 | 0.038 | 0.039 |
| RelMP | 6,998 | 1,2,3,4,5 | 72.11 ± 1.66 | 84.99 ± 0.49 | +12.88 | 79.21 ± 0.62 | 91.70 ± 1.04 | 0.308 | 0.212 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 84.6, s2 84.5, s3 85.1, s4 84.1, s5 85.7
- MP compagna (pesi condivisi): s1 75.6, s2 76.3, s3 70.1, s4 74.7, s5 72.1
- MP compagna (pesi separati): s1 76.3, s2 84.0, s3 68.8, s4 74.9, s5 84.0
- RelMP: s1 84.6, s2 85.5, s3 85.3, s4 84.2, s5 85.4

### sachs
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 12,403 | 1,2,3,4,5 | 66.31 ± 0.69 | 79.08 ± 0.51 | +12.77 | 69.51 ± 0.52 | 73.73 ± 1.41 | 0.279 | 0.172 |
| MP compagna (pesi condivisi) | 11,268 | 1,2,3,4,5 | 66.55 ± 0.88 | 66.28 ± 0.56 | -0.27 | 66.50 ± 0.58 | 73.76 ± 1.45 | 0.091 | 0.022 |
| MP compagna (pesi separati) | 14,776 | 1,2,3,4,5 | 66.29 ± 0.89 | 76.46 ± 2.48 | +10.17 | 68.59 ± 1.23 | 73.83 ± 1.52 | 0.162 | 0.105 |
| RelMP | 13,160 | 1,2,3,4,5 | 66.37 ± 0.79 | 79.07 ± 0.49 | +12.70 | 69.53 ± 0.69 | 73.67 ± 1.49 | 0.279 | 0.175 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 79.0, s2 79.6, s3 78.3, s4 78.8, s5 79.7
- MP compagna (pesi condivisi): s1 66.8, s2 65.8, s3 66.0, s4 67.1, s5 65.8
- MP compagna (pesi separati): s1 77.1, s2 77.6, s3 71.6, s4 77.4, s5 78.6
- RelMP: s1 79.6, s2 79.4, s3 78.2, s4 78.9, s5 79.3

### insurance
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 35,507 | 1,2,3,4,5 | 67.85 ± 1.22 | 70.86 ± 1.08 | +3.01 | 68.54 ± 1.18 | 79.21 ± 0.86 | 0.269 | 0.112 |
| MP compagna (pesi condivisi) | 28,158 | 1,2,3,4,5 | 67.77 ± 1.39 | 68.66 ± 1.39 | +0.89 | 67.85 ± 1.37 | 79.34 ± 0.87 | 0.103 | 0.020 |
| MP compagna (pesi separati) | 46,099 | 1,2,3,4,5 | 68.01 ± 1.24 | 69.99 ± 0.45 | +1.98 | 68.36 ± 1.06 | 79.35 ± 0.90 | 0.149 | 0.019 |
| RelMP | 37,090 | 1,2,3,4,5 | 68.03 ± 1.37 | 71.01 ± 1.18 | +2.98 | 68.60 ± 1.39 | 79.30 ± 0.87 | 0.234 | 0.074 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 69.9, s2 72.9, s3 71.0, s4 70.7, s5 69.9
- MP compagna (pesi condivisi): s1 69.5, s2 71.0, s3 67.9, s4 67.8, s5 67.2
- MP compagna (pesi separati): s1 69.7, s2 70.8, s3 69.6, s4 69.7, s5 70.1
- RelMP: s1 70.3, s2 73.3, s3 71.0, s4 70.4, s5 70.1

### alarm
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 37,502 | 1,2,3,4,5 | 63.34 ± 1.01 | 81.29 ± 0.73 | +17.95 | 71.24 ± 0.63 | 92.10 ± 0.20 | 0.384 | 0.097 |
| MP compagna (pesi condivisi) | 33,405 | 1,2,3,4,5 | 63.39 ± 0.94 | 78.38 ± 1.09 | +14.99 | 70.11 ± 0.98 | 92.13 ± 0.24 | 0.108 | 0.049 |
| MP compagna (pesi separati) | 45,209 | 1,2,3,4,5 | 64.01 ± 0.99 | 80.52 ± 0.73 | +16.51 | 71.63 ± 0.75 | 92.20 ± 0.24 | 0.160 | 0.057 |
| RelMP | 39,633 | 1,2,3,4,5 | 63.73 ± 0.65 | 82.06 ± 0.72 | +18.33 | 71.85 ± 0.81 | 92.07 ± 0.22 | 0.392 | 0.093 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 80.9, s2 82.3, s3 81.6, s4 80.1, s5 81.5
- MP compagna (pesi condivisi): s1 79.5, s2 79.4, s3 76.5, s4 78.1, s5 78.4
- MP compagna (pesi separati): s1 81.5, s2 81.0, s3 80.3, s4 79.4, s5 80.5
- RelMP: s1 82.5, s2 82.8, s3 81.7, s4 80.8, s5 82.5

### hailfinder
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 44,330 | 1,2,3,4,5 | 73.39 ± 1.96 | 99.94 ± 0.10 | +26.55 | 78.00 ± 1.61 | 72.87 ± 0.79 | 0.324 | 0.062 |
| MP compagna (pesi condivisi) | 38,582 | 1,2,3,4,5 | 73.30 ± 2.01 | 96.20 ± 1.29 | +22.90 | 77.15 ± 1.66 | 73.40 ± 0.54 | 0.159 | 0.026 |
| MP compagna (pesi separati) | 50,824 | 1,2,3,4,5 | 73.81 ± 2.22 | 99.89 ± 0.16 | +26.08 | 78.23 ± 1.91 | 73.49 ± 0.54 | 0.250 | 0.048 |
| RelMP | 43,337 | 1,2,3,4,5 | 73.80 ± 2.13 | 100.00 ± 0.00 | +26.20 | 78.34 ± 1.83 | 73.33 ± 0.73 | 0.307 | 0.059 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 100.0, s2 100.0, s3 99.9, s4 99.8, s5 100.0
- MP compagna (pesi condivisi): s1 94.6, s2 97.5, s3 97.9, s4 95.1, s5 96.0
- MP compagna (pesi separati): s1 100.0, s2 100.0, s3 99.8, s4 100.0, s5 99.6
- RelMP: s1 100.0, s2 100.0, s3 100.0, s4 100.0, s5 100.0

### asia_reduced
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 3,838 | 1,2,3,4,5 | 71.88 ± 2.12 | 83.88 ± 0.28 | +12.00 | 75.96 ± 1.42 | 80.43 ± 2.29 | 0.372 | 0.334 |
| MP compagna (pesi condivisi) | 3,880 | 1,2,3,4,5 | 71.61 ± 2.04 | 73.87 ± 1.90 | +2.26 | 72.38 ± 1.74 | 80.49 ± 2.09 | 0.035 | 0.025 |
| MP compagna (pesi separati) | 4,022 | 1,2,3,4,5 | 71.70 ± 2.05 | 76.73 ± 3.04 | +5.03 | 73.37 ± 1.71 | 80.46 ± 2.10 | 0.066 | 0.061 |
| RelMP | 3,994 | 1,2,3,4,5 | 71.73 ± 2.14 | 83.82 ± 0.35 | +12.09 | 75.85 ± 1.39 | 80.37 ± 2.21 | 0.353 | 0.313 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 83.8, s2 84.0, s3 83.6, s4 83.7, s5 84.4
- MP compagna (pesi condivisi): s1 73.4, s2 75.6, s3 70.7, s4 73.6, s5 76.1
- MP compagna (pesi separati): s1 72.8, s2 79.3, s3 74.2, s4 76.5, s5 80.9
- RelMP: s1 83.4, s2 84.0, s3 83.7, s4 83.6, s5 84.4

### alarm_reduced
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 9,194 | 1,2,3,4,5 | 63.86 ± 0.83 | 81.48 ± 0.98 | +17.62 | 71.30 ± 0.96 | 82.59 ± 0.73 | 0.493 | 0.345 |
| MP compagna (pesi condivisi) | 9,113 | 1,2,3,4,5 | 63.89 ± 1.29 | 74.31 ± 5.92 | +10.42 | 68.22 ± 2.95 | 82.61 ± 0.70 | 0.200 | 0.155 |
| MP compagna (pesi separati) | 10,164 | 1,2,3,4,5 | 63.72 ± 1.01 | 78.34 ± 1.35 | +14.62 | 69.35 ± 0.95 | 82.50 ± 0.71 | 0.201 | 0.175 |
| RelMP | 9,612 | 1,2,3,4,5 | 63.87 ± 1.03 | 82.28 ± 1.06 | +18.41 | 71.25 ± 0.85 | 82.68 ± 0.70 | 0.502 | 0.349 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 81.2, s2 82.8, s3 81.7, s4 79.9, s5 81.7
- MP compagna (pesi condivisi): s1 78.5, s2 78.9, s3 78.1, s4 63.5, s5 72.5
- MP compagna (pesi separati): s1 78.3, s2 79.2, s3 80.1, s4 76.1, s5 78.0
- RelMP: s1 83.0, s2 83.5, s3 82.3, s4 80.3, s5 82.2
