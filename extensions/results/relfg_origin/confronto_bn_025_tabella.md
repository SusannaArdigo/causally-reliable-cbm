Accuratezze del task in %, media ± deviazione standard sui seed. "Prima" = nessuna correzione; "Dopo tutte" = tutti i concetti della policy nodes_true corretti col valore vero. C2BM e RelMP: risultati del 2/12 (stessi dati, stesso autoencoder train-only, stessi seed).

### asia
| Modello | Parametri | Seed | Prima | Dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM (2/12) | 6,736 | 1,2,3,4,5 | 72.07 ± 1.87 | 84.80 ± 0.54 | +12.73 | 79.09 ± 0.72 | 91.81 ± 0.95 | 0.239 | 0.199 |
| RelMP (2/12) | 6,998 | 1,2,3,4,5 | 72.11 ± 1.66 | 84.99 ± 0.49 | +12.88 | 79.21 ± 0.62 | 91.70 ± 1.04 | 0.308 | 0.212 |
| RelFG, correzioni = do | 6,998 | 1,2,3,4,5 | 71.90 ± 1.86 | 84.93 ± 0.54 | +13.03 | 79.11 ± 0.70 | 91.71 ± 1.01 | 0.305 | 0.217 |
| RelFG, correzioni = obs | 6,998 | 1,2,3,4,5 | 71.90 ± 1.86 | 84.93 ± 0.54 | +13.03 | 79.11 ± 0.70 | 91.71 ± 1.01 | 0.306 | 0.221 |

Per seed, dopo tutte le correzioni:
- C2BM (2/12): s1 84.6, s2 84.5, s3 85.1, s4 84.1, s5 85.7
- RelMP (2/12): s1 84.6, s2 85.5, s3 85.3, s4 84.2, s5 85.4
- RelFG, correzioni = do: s1 84.3, s2 85.5, s3 85.3, s4 84.2, s5 85.4
- RelFG, correzioni = obs: s1 84.3, s2 85.5, s3 85.3, s4 84.2, s5 85.4

### sachs
| Modello | Parametri | Seed | Prima | Dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM (2/12) | 12,403 | 1,2,3,4,5 | 66.31 ± 0.69 | 79.08 ± 0.51 | +12.77 | 69.51 ± 0.52 | 73.73 ± 1.41 | 0.279 | 0.172 |
| RelMP (2/12) | 13,160 | 1,2,3,4,5 | 66.37 ± 0.79 | 79.07 ± 0.49 | +12.70 | 69.53 ± 0.69 | 73.67 ± 1.49 | 0.279 | 0.175 |
| RelFG, correzioni = do | 13,160 | 1,2,3,4,5 | 66.45 ± 0.78 | 78.90 ± 0.96 | +12.45 | 69.48 ± 0.75 | 73.73 ± 1.43 | 0.279 | 0.165 |
| RelFG, correzioni = obs | 13,160 | 1,2,3,4,5 | 66.45 ± 0.78 | 78.90 ± 0.96 | +12.45 | 69.48 ± 0.75 | 73.73 ± 1.43 | 0.297 | 0.193 |

Per seed, dopo tutte le correzioni:
- C2BM (2/12): s1 79.0, s2 79.6, s3 78.3, s4 78.8, s5 79.7
- RelMP (2/12): s1 79.6, s2 79.4, s3 78.2, s4 78.9, s5 79.3
- RelFG, correzioni = do: s1 79.4, s2 79.5, s3 77.1, s4 79.7, s5 78.8
- RelFG, correzioni = obs: s1 79.4, s2 79.5, s3 77.1, s4 79.7, s5 78.8

### insurance
| Modello | Parametri | Seed | Prima | Dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM (2/12) | 35,507 | 1,2,3,4,5 | 67.85 ± 1.22 | 70.86 ± 1.08 | +3.01 | 68.54 ± 1.18 | 79.21 ± 0.86 | 0.269 | 0.112 |
| RelMP (2/12) | 37,090 | 1,2,3,4,5 | 68.03 ± 1.37 | 71.01 ± 1.18 | +2.98 | 68.60 ± 1.39 | 79.30 ± 0.87 | 0.234 | 0.074 |
| RelFG, correzioni = do | 37,090 | 1,2,3,4,5 | 68.24 ± 1.36 | 70.87 ± 1.19 | +2.63 | 68.80 ± 1.33 | 79.40 ± 0.82 | 0.224 | 0.071 |

Per seed, dopo tutte le correzioni:
- C2BM (2/12): s1 69.9, s2 72.9, s3 71.0, s4 70.7, s5 69.9
- RelMP (2/12): s1 70.3, s2 73.3, s3 71.0, s4 70.4, s5 70.1
- RelFG, correzioni = do: s1 70.1, s2 73.2, s3 70.3, s4 70.7, s5 70.1

### alarm
| Modello | Parametri | Seed | Prima | Dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM (2/12) | 37,502 | 1,2,3,4,5 | 63.34 ± 1.01 | 81.29 ± 0.73 | +17.95 | 71.24 ± 0.63 | 92.10 ± 0.20 | 0.384 | 0.097 |
| RelMP (2/12) | 39,633 | 1,2,3,4,5 | 63.73 ± 0.65 | 82.06 ± 0.72 | +18.33 | 71.85 ± 0.81 | 92.07 ± 0.22 | 0.392 | 0.093 |
| RelFG, correzioni = do | 39,633 | 1,2,3,4,5 | 63.83 ± 0.88 | 82.56 ± 1.19 | +18.73 | 71.76 ± 0.84 | 92.13 ± 0.21 | 0.346 | 0.091 |

Per seed, dopo tutte le correzioni:
- C2BM (2/12): s1 80.9, s2 82.3, s3 81.6, s4 80.1, s5 81.5
- RelMP (2/12): s1 82.5, s2 82.8, s3 81.7, s4 80.8, s5 82.5
- RelFG, correzioni = do: s1 82.9, s2 84.3, s3 81.7, s4 80.8, s5 83.1

### hailfinder
| Modello | Parametri | Seed | Prima | Dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM (2/12) | 44,330 | 1,2,3,4,5 | 73.39 ± 1.96 | 99.94 ± 0.10 | +26.55 | 78.00 ± 1.61 | 72.87 ± 0.79 | 0.324 | 0.062 |
| RelMP (2/12) | 43,337 | 1,2,3,4,5 | 73.80 ± 2.13 | 100.00 ± 0.00 | +26.20 | 78.34 ± 1.83 | 73.33 ± 0.73 | 0.307 | 0.059 |
| RelFG, correzioni = do | 43,337 | 1,2,3,4,5 | 73.90 ± 2.16 | 99.90 ± 0.09 | +26.00 | 78.47 ± 1.87 | 73.36 ± 0.71 | 0.299 | 0.058 |

Per seed, dopo tutte le correzioni:
- C2BM (2/12): s1 100.0, s2 100.0, s3 99.9, s4 99.8, s5 100.0
- RelMP (2/12): s1 100.0, s2 100.0, s3 100.0, s4 100.0, s5 100.0
- RelFG, correzioni = do: s1 100.0, s2 99.8, s3 99.8, s4 99.9, s5 100.0

### asia_reduced
| Modello | Parametri | Seed | Prima | Dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM (2/12) | 3,838 | 1,2,3,4,5 | 71.88 ± 2.12 | 83.88 ± 0.28 | +12.00 | 75.96 ± 1.42 | 80.43 ± 2.29 | 0.372 | 0.334 |
| RelMP (2/12) | 3,994 | 1,2,3,4,5 | 71.73 ± 2.14 | 83.82 ± 0.35 | +12.09 | 75.85 ± 1.39 | 80.37 ± 2.21 | 0.353 | 0.313 |
| C2BM (rilanciato, controllo) | 3,838 | 1 | 72.20 ± 0.00 | 83.80 ± 0.00 | +11.60 | 75.87 ± 0.00 | 81.22 ± 0.00 | 0.320 | 0.303 |
| RelFG, correzioni = do | 3,994 | 1,2,3,4,5 | 71.81 ± 1.63 | 83.37 ± 0.92 | +11.56 | 75.75 ± 1.37 | 80.37 ± 2.28 | 0.314 | 0.277 |
| RelFG, correzioni = obs | 3,994 | 1,2,3,4,5 | 71.81 ± 1.63 | 83.37 ± 0.92 | +11.56 | 75.75 ± 1.37 | 80.37 ± 2.28 | 0.314 | 0.277 |

Per seed, dopo tutte le correzioni:
- C2BM (2/12): s1 83.8, s2 84.0, s3 83.6, s4 83.7, s5 84.4
- RelMP (2/12): s1 83.4, s2 84.0, s3 83.7, s4 83.6, s5 84.4
- C2BM (rilanciato, controllo): s1 83.8
- RelFG, correzioni = do: s1 82.9, s2 84.0, s3 81.8, s4 83.6, s5 84.5
- RelFG, correzioni = obs: s1 82.9, s2 84.0, s3 81.8, s4 83.6, s5 84.5

### alarm_reduced
| Modello | Parametri | Seed | Prima | Dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM (2/12) | 9,194 | 1,2,3,4,5 | 63.86 ± 0.83 | 81.48 ± 0.98 | +17.62 | 71.30 ± 0.96 | 82.59 ± 0.73 | 0.493 | 0.345 |
| RelMP (2/12) | 9,612 | 1,2,3,4,5 | 63.87 ± 1.03 | 82.28 ± 1.06 | +18.41 | 71.25 ± 0.85 | 82.68 ± 0.70 | 0.502 | 0.349 |
| C2BM (rilanciato, controllo) | 9,194 | 1 | 64.35 ± 0.00 | 81.20 ± 0.00 | +16.85 | 71.19 ± 0.00 | 83.72 ± 0.00 | 0.457 | 0.340 |
| RelFG, correzioni = do | 9,612 | 1,2,3,4,5 | 63.68 ± 0.95 | 81.99 ± 0.92 | +18.31 | 71.02 ± 0.92 | 82.64 ± 0.82 | 0.486 | 0.323 |
| RelFG, correzioni = obs | 9,612 | 1,2,3,4,5 | 63.68 ± 0.95 | 81.99 ± 0.92 | +18.31 | 71.02 ± 0.92 | 82.64 ± 0.82 | 0.486 | 0.323 |

Per seed, dopo tutte le correzioni:
- C2BM (2/12): s1 81.2, s2 82.8, s3 81.7, s4 79.9, s5 81.7
- RelMP (2/12): s1 83.0, s2 83.5, s3 82.3, s4 80.3, s5 82.2
- C2BM (rilanciato, controllo): s1 81.2
- RelFG, correzioni = do: s1 83.0, s2 82.2, s3 82.2, s4 80.3, s5 82.3
- RelFG, correzioni = obs: s1 83.0, s2 82.2, s3 82.2, s4 80.3, s5 82.3

### Riepilogo: accuratezza dopo tutte le correzioni
| Dataset | C2BM | RelMP | RelFG (do) | RelFG (obs) |
|---|---|---|---|---|
| asia | 84.80 | 84.99 | 84.93 | 84.93 |
| sachs | 79.08 | 79.07 | 78.90 | 78.90 |
| insurance | 70.86 | 71.01 | 70.87 | — |
| alarm | 81.29 | 82.06 | 82.56 | — |
| hailfinder | 99.94 | 100.00 | 99.90 | — |
| asia_reduced | 83.88 | 83.82 | 83.37 | 83.37 |
| alarm_reduced | 81.48 | 82.28 | 81.99 | 81.99 |
