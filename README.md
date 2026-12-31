# HE-RRWNet

Code, weights, and results of the paper "HE-RRWNet: A Lightweight Recursive Refinement Network with Half-UNet and Efficient Channel Attention for Retinal Artery-Vein Segmentation and Classification" by Hezkiel Bram Setiawan, Wiharto, and Heri Prasetyo.

HE-RRWNet segments the vessels of a fundus image and classifies them as arteries and veins. A small base network makes the first maps, and a second small network refines the artery and vein maps five times.

## Results

Artery-vein accuracy (%) on the vessel pixels that each model detects, as the mean and standard deviation over the trained models. The cost is for one RITE image on a Tesla T4.

| | Parameters | GMAC | Latency | RITE | HRF | LES-AV | Fundus-AVSeg |
|:--|--:|--:|--:|:--:|:--:|:--:|:--:|
| **HE-RRWNet** | **0.416M** | **143.0** | **293.9 ms** | 96.25 ± 0.40 | 98.06 ± 0.06 | 94.39 ± 0.72 | 95.10 ± 0.65 |
| RRWNet, published | 62.06M | 1,754.5 | 1,461.7 ms | 96.66 | 97.83 | 94.81 | 95.11 |
| RRWNet, retrained | 62.06M | 1,754.5 | 1,461.7 ms | 96.40 ± 0.43 | 98.12 ± 0.13 | 94.46 ± 0.48 | 95.23 ± 0.14 |

RRWNet has no published maps for Fundus-AVSeg, so its released weights were used there.

## Use

```
pip install -r requirements.txt
python prepare.py                  # download and prepare the test data
python test.py RITE                # predict and score the test images with the weights in this repository
python compare.py                  # test scores and 95% intervals from results/counts.csv
python train.py --dataset RITE --fold 0 --seed 77
python cost.py RITE
```

The defaults of `train.py` are the final setting. RRWNet is trained with

```
python train.py --model RRWNet --images enhanced --iterations 6 --optimizer Adam --learning-rate 1e-4 --weight-decay 0 --vessel-weight 1
```

A GPU is needed for everything except `prepare.py`, `compare.py`, and `test.py --score-only`.

## Images

`prepare.py` downloads [LES-AV](https://doi.org/10.6084/m9.figshare.11857698) and [Fundus-AVSeg](https://doi.org/10.6084/m9.figshare.27938034). [RITE](https://eye.medicine.uiowa.edu/rite-dataset) is available on request and [HRF](https://www5.cs.fau.de/research/data/fundus-images/) is public. Put them in this layout:

```
data/RITE/train, data/RITE/test, data/HRF/train, data/HRF/test, each with
  original/    color images, RITE with 565 x 584 pixels, HRF resized to a width of 1024 pixels
  av3/         labels: red = artery, green = vein, blue = vessel
  masks/       field of view
  enhanced/    preprocessed images, only needed for RRWNet
```

The files are named `21.png` in RITE and `06_dr.png` in HRF. HRF images 01 to 05 are the test images. The validation folds are in `data.py`.

## Files

| | |
|:--|:--|
| `weights/` | The 12 final models for RITE (four folds, seeds 77, 177, and 277) and 4 for HRF (four folds, seed 77) |
| `results/counts.csv` | Pixel and path counts of every test image and model. The scores of HE-RRWNet and RRWNet in Tables 4 and 5 are computed from them |
| `results/validation.csv` | Validation scores for each setting, seed, and fold |
| `results/iterations.csv` | Validation scores after each refinement iteration |
| `results/cost.csv` | Four cost measurements for each input size |
| Releases | Predicted maps of HE-RRWNet for all test images |

## Settings

- **Seeds.** Fold n is trained with the seed plus n. Some GPU operations are not deterministic, so training HE-RRWNet again with the same seed gives a slightly different model.
- **Loss.** Binary cross-entropy for arteries, veins, and vessels, with weight 0.5 for vessels. The base network has weight 1 and iteration k has weight 2k/(K(K + 1)), so the weights of the K iterations sum to 1.
- **Checkpoint.** Each training keeps the epoch with the lowest validation loss and stops after 200 epochs without improvement.
- **Final setting.** It has the highest mean validation F1-score of the six settings with five iterations. The test result is the mean over all final models.
- **Classes.** A pixel gets the class with the larger value. If both are zero, it counts half for each class. Maps are stored with 8 bits, resized to the size of the labels, and thresholded last.
- **Masks.** RITE, HRF, and LES-AV are scored inside the masks that `prepare.py` downloads. Fundus-AVSeg has no masks, so the largest bright region is used.

## License

MIT. Parts of the code and the evaluation data come from [RRWNet](https://github.com/j-morano/rrwnet), and the path metric follows [dvae-refiner](https://github.com/rjtaraujo/dvae-refiner).
