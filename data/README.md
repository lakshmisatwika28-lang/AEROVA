\# Data



This folder is gitignored (except this file). Datasets are downloaded here, never committed.



\## Dataset



Sen1Floods11: Sentinel-1 radar chips with hand-labeled flood masks.

Source: gs://sen1floods11 (public bucket), https://github.com/cloudtostreet/Sen1Floods11



\## Download the sample chip (used by the tests)



From the project root, in cmd:



```

mkdir data\\raw

curl -L -o data\\raw\\Bolivia\_103757\_S1Hand.tif https://storage.googleapis.com/sen1floods11/v1.1/data/flood\_events/HandLabeled/S1Hand/Bolivia\_103757\_S1Hand.tif

curl -L -o data\\raw\\Bolivia\_103757\_LabelHand.tif https://storage.googleapis.com/sen1floods11/v1.1/data/flood\_events/HandLabeled/LabelHand/Bolivia\_103757\_LabelHand.tif

```



\## Label values (verified on the sample chip)



| Value | Meaning |

|---|---|

| 1 | water |

| 0 | not water |

| -1 | no data, must be excluded from loss and metrics |



Radar chips have 2 bands (VV, VH), float32, EPSG:4326, nodata = NaN.

