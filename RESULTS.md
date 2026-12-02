## Tabla 0. Gauge gap base↔instruct (pesos de normalización)

n=45  media=0.00182  mediana=0.00169  max=0.00506

## Tabla 9. Verificación analítica (H1) y simetría exacta (H3)

H1: canal gauge con s=ln2 → m_teórico−1 = 0.125000, ratio q medido = 0.124998, error de norma = 1.2e-07

H3: ‖canon(θ)−canon(θ^γ)‖/‖canon(θ)‖ = 1.2e-08

H3: CE en α∈{0,0.5,1} = 2.688334, 2.688334, 2.688334 → barrera = 0.00e+00

## Tabla 4. Mismo modelo, dos gauges: merge ingenuo vs canonicalizado (H4)

| α | CE naive | top-1 naive | CE canon | top-1 canon |
|:---|---:|---:|---:|---:|
| 0.0 | 2.6883 | 47.42 | 2.6883 | 47.42 |
| 0.5 | 7.1856 | 8.43 | 2.6883 | 47.42 |
| 1.0 | 2.6883 | 47.42 | 2.6883 | 47.42 |

B_mid naive = **4.497** nats · B_mid canonicalizado = **0.0000** nats

## Tabla 2. Dosis-respuesta del gauge continuo (D1)

| capas | σ=0.020 | σ=0.050 | σ=0.100 | σ=0.250 | σ=0.500 | σ=0.693 | σ=1.000 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | -0.0000 | -0.0000 | -0.0001 | -0.0004 | -0.0015 | -0.0006 | 0.1482 |
| 4 | -0.0000 | -0.0001 | -0.0003 | -0.0015 | 0.0171 | 0.0573 | 0.4705 |
| 11 | 0.0000 | 0.0002 | 0.0006 | 0.0048 | 0.0522 | 0.1685 | 2.0779 |
| 22 | 0.0001 | 0.0004 | 0.0016 | 0.0109 | 0.0611 | 0.2354 | 4.5240 |
| **E[g]−1** | 0.0001 | 0.0006 | 0.0025 | 0.0159 | 0.0665 | 0.1355 | 0.3233 |

Invariancia del endpoint gauged: max |ΔCE| = 0.00e+00 nats (la función no cambia; solo las coordenadas).

## Tabla 6. Gauge γ de exp.py (capa 0 vs todas)

| n capas | σ | B_mid | barrera máx | g min | g med | g max |
|:---|---:|---:|---:|---:|---:|---:|
| 1 | 0.6931 | -0.0006 | 0.0000 | 1.000 | 1.059 | 3.876 |
| 22 | 0.6931 | 0.2354 | 0.2354 | 1.000 | 1.056 | 4.720 |
| 22 | 1.3863 | 8.6762 | 8.6762 | 1.000 | 1.236 | 71.245 |

## Tabla 3. Barrera vs exactitud de la permutación recuperada (D2)

| f nominal | f real | B_mid | top-1 | ΔCE extremo |
|:---|---:|---:|---:|---:|
| 1.000 | 1.0000 | 0.0000 | 47.42 | +0.0e+00 |
| 0.999 | 0.9992 | 0.0001 | 47.42 | +0.0e+00 |
| 0.990 | 0.9903 | 0.0236 | 47.62 | +0.0e+00 |
| 0.950 | 0.9507 | 0.0932 | 46.33 | +0.0e+00 |
| 0.900 | 0.9005 | 0.1859 | 45.54 | +0.0e+00 |
| 0.750 | 0.7515 | 0.4095 | 41.27 | +0.0e+00 |
| 0.500 | 0.5015 | 6.6095 | 0.20 | +0.0e+00 |
| 0.250 | 0.2506 | 7.0466 | 0.00 | +0.0e+00 |

## Tabla 5. Permutaciones: barrera cruda y recuperación (H4/H9)

Barrera de permutación (chat vs π(chat), π única): B_mid = **8.884** nats, top-1 midpoint -47.4 pp.

| σ ruido | frac exacta | colisiones |
|:---|---:|---:|
| 0.000 | 1.0000 | 0 |
| 0.050 | 1.0000 | 0 |
| 0.100 | 0.9996 | 50 |
| 0.130 | 0.9914 | 1032 |
| 0.150 | 0.9638 | 4189 |
| 0.200 | 0.7434 | 24052 |
| 0.300 | 0.2702 | 43286 |
| 0.500 | 0.0425 | 45716 |
| 1.000 | 0.0039 | 45717 |
| 2.000 | 0.0010 | 45731 |

## Tabla 1. Base↔instruct: perfil CE(α) fino (D3)

| bloque | α=0.000 | α=0.125 | α=0.250 | α=0.375 | α=0.500 | α=0.625 | α=0.750 | α=0.875 | α=1.000 | α* | Δ vs extremo |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wiki_Large_language_model.txt@0 | 2.6183 | 2.6118 | 2.6085 | 2.6088 | 2.6132 | 2.6224 | 2.6374 | 2.6591 | 2.6883 | 0.250 | -0.0098 |
| wiki_Large_language_model.txt@1024 | 3.1458 | 3.1437 | 3.1459 | 3.1530 | 3.1657 | 3.1844 | 3.2099 | 3.2432 | 3.2849 | 0.125 | -0.0022 |
| wiki_Linear_algebra.txt@0 | 2.9801 | 2.9752 | 2.9729 | 2.9733 | 2.9768 | 2.9836 | 2.9941 | 3.0089 | 3.0285 | 0.250 | -0.0072 |
| **media** | 2.9148 | 2.9102 | 2.9091 | 2.9117 | 2.9185 | 2.9301 | 2.9471 | 2.9704 | 3.0006 |  |  |

| bloque | α* | CE(α*) | CE(0) | CE(1) | Δ | monótona |
|:---|---:|---:|---:|---:|---:|---:|
| wiki_Large_language_model.txt@0 | 0.250 | 2.6085 | 2.6183 | 2.6883 | -0.0098 | no |
| wiki_Large_language_model.txt@1024 | 0.125 | 3.1437 | 3.1458 | 3.2849 | -0.0022 | no |
| wiki_Linear_algebra.txt@0 | 0.250 | 2.9729 | 2.9801 | 3.0285 | -0.0072 | no |

## Tabla 1b. Base↔instruct: rejilla gruesa de 8 bloques

| bloque | CE(0) base | CE(0.5) | CE(1) instruct | B_mid | Δtop-1 |
|:---|---:|---:|---:|---:|---:|
| wiki_Large_language_model.txt@0 | 2.6183 | 2.6132 | 2.6883 | -0.0401 | 0.695 |
| wiki_Large_language_model.txt@1024 | 3.1458 | 3.1657 | 3.2849 | -0.0497 | 0.050 |
| wiki_Linear_algebra.txt@0 | 2.9801 | 2.9768 | 3.0285 | -0.0276 | 0.149 |
| wiki_Linear_algebra.txt@1024 | 2.4425 | 2.4326 | 2.4944 | -0.0358 | 0.347 |
| wiki_ann.txt@0 | 2.6854 | 2.6661 | 2.7325 | -0.0429 | 0.695 |
| wiki_transformer.txt@0 | 2.7255 | 2.7208 | 2.8013 | -0.0426 | 0.744 |
| wiki_Cross-entropy.txt@0 | 2.7879 | 2.7852 | 2.8418 | -0.0297 | 0.248 |
| wiki_Perplexity.txt@0 | 2.8154 | 2.8189 | 2.9035 | -0.0406 | 0.893 |
| **media** | 2.7751 | 2.7724 | 2.8469 | -0.0386 |  |

B_mid negativo en 8/8 bloques (rango -0.0497 a -0.0276).

## Tabla 10. Control cruzado de arquitectura: GPT-2 (post-norm LayerNorm)

Endpoint gauged (σ=ln2, 12 capas): ΔCE = 0.0e+00 (la función no cambia)

Midpoint naive (dos endpoints = mismo modelo, uno gauged): B_mid = **0.3495** nats, top-1 27.58%

Midpoint canonicalizado: B_mid = **0.0000** nats, top-1 28.97%

| σ | ΔCE extremo | B_mid | top-1 | E[g]−1 |
|:---|---:|---:|---:|---:|
| 0.1000 | 0.0e+00 | 0.0007 | 28.87 | 0.0025 |
| 0.2500 | 0.0e+00 | 0.0079 | 29.27 | 0.0160 |
| 0.5000 | 0.0e+00 | 0.0838 | 29.07 | 0.0669 |
| 0.6931 | 0.0e+00 | 0.3495 | 27.58 | 0.1362 |
| 1.0000 | 0.0e+00 | 3.1918 | 8.83 | 0.3247 |

Profundidad (σ=ln2):

| capas | ΔCE extremo | B_mid |
|:---|---:|---:|
| 1 | 0.0e+00 | 0.0562 |
| 4 | 0.0e+00 | 0.1543 |
| 12 | 0.0e+00 | 0.3495 |

Permutación del MLP: B_mid = **5.9819** nats, top-1 midpoint 1.79%

## Tabla 7. Escalado de temperatura como explicación (H7, falsado)

| T ajustada | R² global | R² por token | MSE crudo | MSE con T |
|:---|---:|---:|---:|---:|
| 0.9548 | -0.1889 | -0.3099 | 0.3129 | 0.3720 |
| 1.0474 | +0.0592 | +0.0925 | 0.3129 | 0.2943 |

## Tabla 8. Punto medio vs mejor extremo en tokens discrepantes (H6)

| bloque | acuerdo % | n discrepan | top-1 mid | mejor extremo | Δ en discrepantes (pp) |
|:---|---:|---:|---:|---:|---:|
| wiki_Large_language_model.txt@0 | 82.1 | 180 | 48.91 | 22.78 | -0.556 |
| wiki_Large_language_model.txt@1024 | 79.6 | 206 | 39.98 | 16.02 | -0.485 |
| wiki_Linear_algebra.txt@0 | 83.9 | 162 | 41.87 | 12.35 | +0.617 |
| wiki_Linear_algebra.txt@1024 | 81.2 | 190 | 48.51 | 21.05 | -1.053 |
| wiki_ann.txt@0 | 80.4 | 198 | 46.73 | 17.68 | +3.535 |
| wiki_transformer.txt@0 | 84.0 | 161 | 47.02 | 16.15 | +4.348 |
| wiki_Cross-entropy.txt@0 | 83.4 | 167 | 46.13 | 16.77 | +0.599 |
| wiki_Perplexity.txt@0 | 82.3 | 178 | 44.05 | 14.61 | +5.056 |

Media Δ en tokens discrepantes: **+1.508 pp** (sd 2.425, gana en 5/8 bloques)
