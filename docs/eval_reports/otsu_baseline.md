\# Otsu baseline evaluation



Method: for each chip, Otsu thresholding on the VH band (dB). Pixels darker than the threshold are called water. Threshold is chosen per chip, using only pixels with radar data.



Data: Sen1Floods11 hand-labeled test split (90 listed chips). 1 chip has no radar data and 1 more has no labeled pixels, so 88 chips are scored. Only pixels with both radar data and a human label are counted. Label -1 (no data) is excluded.



\## Results (pooled over all scored pixels)



| Precision | Recall | IoU | Dice |

|---|---|---|---|

| 0.253 | 0.729 | 0.231 | 0.376 |



Counts: TP 1,832,911, FP 5,407,057, FN 682,097.



Per-chip IoU: mean 0.221, median 0.051. 7 chips scored exactly 0.



\## Where the false alarms come from



| Group (human-labeled water share) | Chips | Precision | Recall | IoU |

|---|---|---|---|---|

| Under 1% (little or no water) | 28 | 0.008 | 0.819 | 0.008 |

| 1% or more | 60 | 0.391 | 0.728 | 0.341 |



About 48% of all false-alarm pixels come from the 28 chips with little or no water. Otsu always splits a chip into a dark and a bright group, so it marks water even when there is none.



\## Findings



\- Otsu finds most real water (recall about 0.73) but also marks a lot of dry land.

\- Even on chips with real flood, IoU is only 0.34, so Otsu is weak on this data and not only on dry chips.

\- The single Bolivia chip used for the first test (IoU 0.80) was an unusually easy case.



\## Limitations



\- The 1% group cut-off is arbitrary. It uses human labels, so it explains the problem but is not a usable method.

\- Reasons for false alarms on chips with water (shadow, smooth ground, speckle noise) are untested guesses.

\- Per-chip IoU is 0 on dry chips by definition (0 divided by 0 returns 0 in our code).

\- Otsu uses only the VH band. VV and other tuning were not tried.



\## Reproduce



```

python ml\\download\_split.py

python -m ml.evaluate\_otsu

python -m ml.otsu\_by\_group

```

