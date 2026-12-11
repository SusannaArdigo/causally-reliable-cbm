Accuratezze in %, media ± deviazione standard sui seed. "Prima" = nessuna correzione dei concetti; "Dopo tutte" = tutti i concetti corretti con il valore vero (policy nodes_true). Sensibilità = quanto cambia la previsione di un figlio quando si fissa il padre (0 = lo ignora, 1 = cambia del tutto).

### colormnist
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 41,867 | 1,2,3,4,5 | 80.01 ± 0.24 | 100.00 ± 0.00 | +19.99 | 90.01 ± 0.12 | 64.46 ± 0.52 | 0.545 | 0.545 |
| MP compagna (pesi condivisi) | 42,729 | 1,2,3,4,5 | 79.41 ± 0.29 | 100.00 ± 0.00 | +20.59 | 89.70 ± 0.14 | 64.43 ± 0.35 | 0.524 | 0.524 |
| MP compagna (pesi separati) | 42,729 | 1,2,3,4,5 | 79.41 ± 0.29 | 100.00 ± 0.00 | +20.59 | 89.70 ± 0.14 | 64.43 ± 0.35 | 0.524 | 0.524 |
| RelMP | 42,517 | 1,2,3,4,5 | 80.03 ± 0.20 | 100.00 ± 0.00 | +19.97 | 90.01 ± 0.10 | 64.52 ± 0.48 | 0.550 | 0.550 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 100.0, s2 100.0, s3 100.0, s4 100.0, s5 100.0
- MP compagna (pesi condivisi): s1 100.0, s2 100.0, s3 100.0, s4 100.0, s5 100.0
- MP compagna (pesi separati): s1 100.0, s2 100.0, s3 100.0, s4 100.0, s5 100.0
- RelMP: s1 100.0, s2 100.0, s3 100.0, s4 100.0, s5 100.0

### celeba
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 45,288 | 1,2,3,4,5 | 74.27 ± 0.13 | 79.54 ± 0.12 | +5.28 | 76.05 ± 0.17 | 80.96 ± 0.05 | 0.118 | 0.089 |
| MP compagna (pesi condivisi) | 44,158 | 1,2,3,4,5 | 74.33 ± 0.06 | 78.90 ± 0.37 | +4.57 | 75.91 ± 0.12 | 81.05 ± 0.05 | 0.096 | 0.073 |
| MP compagna (pesi separati) | 50,944 | 1,2,3,4,5 | 74.23 ± 0.20 | 79.47 ± 0.19 | +5.25 | 75.99 ± 0.17 | 81.01 ± 0.07 | 0.104 | 0.084 |
| RelMP | 45,732 | 1,2,3,4,5 | 74.33 ± 0.15 | 79.58 ± 0.15 | +5.24 | 76.09 ± 0.17 | 81.01 ± 0.05 | 0.117 | 0.087 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 79.4, s2 79.6, s3 79.7, s4 79.5, s5 79.6
- MP compagna (pesi condivisi): s1 79.2, s2 79.4, s3 78.9, s4 78.3, s5 78.8
- MP compagna (pesi separati): s1 79.4, s2 79.1, s3 79.6, s4 79.6, s5 79.6
- RelMP: s1 79.8, s2 79.7, s3 79.4, s4 79.6, s5 79.4

### cub_causal_struct
| Modello | Parametri | Seed | Acc. task prima | Acc. task dopo tutte | Guadagno | Media sui livelli | Acc. concetti | Sens. padre→figlio | Sens. task |
|---|---|---|---|---|---|---|---|---|---|
| C2BM originale | 154,523 | 1,2,3,4,5 | 56.99 ± 0.73 | 100.00 ± 0.00 | +43.01 | 66.49 ± 0.51 | 80.09 ± 0.25 | 0.311 | 0.224 |
| MP compagna (pesi condivisi) | 153,924 | 1,2,3,4,5 | 57.06 ± 0.86 | 97.15 ± 1.63 | +40.09 | 65.78 ± 0.58 | 80.10 ± 0.49 | 0.304 | 0.204 |
| MP compagna (pesi separati) | 159,165 | 1,2,3,4,5 | 57.27 ± 1.88 | 99.79 ± 0.14 | +42.52 | 66.38 ± 1.13 | 80.10 ± 0.22 | 0.283 | 0.210 |
| RelMP | 154,878 | 1,2,3,4,5 | 56.42 ± 1.56 | 100.00 ± 0.00 | +43.58 | 66.32 ± 0.79 | 79.97 ± 0.22 | 0.324 | 0.232 |

Per seed, accuratezza task dopo tutte le correzioni:
- C2BM originale: s1 100.0, s2 100.0, s3 100.0, s4 100.0, s5 100.0
- MP compagna (pesi condivisi): s1 98.4, s2 98.1, s3 97.2, s4 98.0, s5 94.0
- MP compagna (pesi separati): s1 99.6, s2 99.9, s3 99.7, s4 99.9, s5 99.8
- RelMP: s1 100.0, s2 100.0, s3 100.0, s4 100.0, s5 100.0
