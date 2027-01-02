\# U-Net vs Otsu baseline



Both methods scored on the Sen1Floods11 hand-labeled test split, on the same pixels: only pixels with radar data and a human label (label -1 excluded). Both have 2,515,008 human-water pixels in the scored area.



\## Pooled results



| | Precision | Recall | IoU | Dice |

|---|---|---|---|---|

| Otsu (VH band, per-chip threshold) | 0.253 | 0.729 | 0.231 | 0.376 |

| U-Net (epoch 14 of 20) | 0.759 | 0.786 | 0.629 | 0.772 |



U-Net counts: TP 1,975,923, FP 628,537, FN 539,085.



\## By amount of water (human-labeled share of the chip)



| Group | Method | Chips | Precision | Recall | IoU |

|---|---|---|---|---|---|

| Under 1% water | Otsu | 28 | 0.008 | 0.819 | 0.008 |

| Under 1% water | U-Net | 28 | 0.057 | 0.425 | 0.053 |

| 1% or more | Otsu | 60 | 0.391 | 0.728 | 0.341 |

| 1% or more | U-Net | 60 | 0.815 | 0.789 | 0.670 |



Per-chip IoU: U-Net mean 0.361, median 0.334 (88 chips). Otsu mean 0.221, median 0.051 (89 chips, so these two are not exactly comparable).



\## Model and training



\- U-Net with 4 levels, 8 starting channels, trained from scratch, inputs VV and VH scaled as (dB + 20) / 10.

\- Loss: binary cross-entropy averaged over valid pixels only. Adam, learning rate 0.001, batch size 4, 20 epochs, seed 0, no data augmentation.

\- The checkpoint with the lowest validation loss was kept (epoch 14, validation loss 0.147). About 31 minutes on a CPU.

\- Water prediction rule: raw score above 0. This threshold was not tuned.



\## Findings



\- The U-Net is much better than Otsu overall: IoU 0.629 vs 0.231.

\- On chips with water, precision roughly doubled (0.815 vs 0.391).

\- On chips with almost no water, the U-Net still produces many false alarms (precision 0.057), although far fewer than Otsu.

\- Validation loss stopped improving around epoch 11 to 14 and became noisy afterwards.



\## Limitations



\- One training run with one seed, so run-to-run variation is unknown.

\- The decision threshold and learning rate were not tuned.

\- Test chips come from the same flood events as the training chips. Generalization to a new region is untested (the held-out Bolivia chips are not scored yet).

\- Dry scenes remain a weakness, which matters for a tool that must say "no flood detected".



\## Reproduce



```

python ml\\download\_split.py train

python ml\\download\_split.py valid

python ml\\download\_split.py test

python -m ml.train\_unet 20

python -m ml.evaluate\_unet

```

The trained weights file (models/unet\_best.pt) is not stored in the repository.

