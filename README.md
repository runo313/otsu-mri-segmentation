# otsu-mri-segmentation

Otsu's method, written from scratch in Python, used to separate the head from the background in an MRI slice.

Based on: N. Otsu, "A Threshold Selection Method from Gray-Level Histograms", IEEE Trans. SMC, 1979.

## What it does

The simplest way to segment an image is to pick one gray level and call every pixel above it "object" and every pixel below it "background". Otsu's method picks that level automatically. It tries every possible threshold and keeps the one that best separates the two groups of pixels. It only uses the image histogram.

## Image

- Slice 15 of MATLAB's built-in `mri` dataset (128 x 128, 8-bit), exported with `data/export_mri_slice.m`
- Two classes: **air** (background, near gray level 0) and **head**
- The original data has only 88 gray levels, so the histogram has small gaps between bars

## How the code works

The main class is `OtsuThreshold` in `src/otsu.py`.

1. `histogram_probabilities()` counts pixels at each gray level and divides by the total, so the values add up to 1
2. `fit()` computes running sums of the histogram, then the between-class variance for every threshold k, and keeps the k with the largest value (k*). It also computes η*, a score from 0 to 1 for how well the image splits into two classes
3. `class_stats()` gives the share of pixels and the average gray level of each class
4. `transform()` returns the mask: `True` where the pixel is brighter than k*

```python
otsu = OtsuThreshold().fit(image)
mask = otsu.transform(image)
print(otsu.k_star, otsu.eta)
```

## How to run

```bash
conda create -n otsu python=3.11 -y
conda activate otsu
pip install -r requirements.txt
python -m ipykernel install --user --name otsu --display-name "Python (otsu)"
```

Then open `notebooks/otsu_mri.ipynb` with the "Python (otsu)" kernel and run all cells. Figures are saved to `figures/` and the results table to `results/results.csv`.

## Results

**Clean image**

| | Value |
|---|---|
| k* (ours) | 90 |
| k* (scikit-image) | 90 |
| Pixels where the masks differ | 0 |
| η* | 0.919 |

**With added noise**

| Noise level | k* | η* | Pixels changed vs clean |
|---|---|---|---|
| 0 | 90 | 0.919 | 0 |
| 5 | 92 | 0.919 | 68 |
| 20 | 95 | 0.900 | 250 |
| 40 | 100 | 0.844 | 689 |

## Takeaways

- This version matches scikit-image exactly on this image.
- Otsu's method does not need a clear valley in the histogram. It still found a good split here.
- It only looks at gray levels, not where pixels are. About 6% of the image (skull, fluid spaces, dark tissue edges) is inside the head but gets labeled as background because it is dark.
- Shuffling all the pixels gives the same threshold and the same score, which shows the method ignores position.
- As noise grows, air and tissue values start to overlap, so any single threshold mislabels some of both. The mask gets white specks in the background and holes in the brain, and η* drops.

## Folder layout

```
data/ MRI slice and the MATLAB export script
src/ otsu.py, the OtsuThreshold class
notebooks/ otsu_mri.ipynb, all steps and figures
figures/ saved plots
results/ results.csv
```