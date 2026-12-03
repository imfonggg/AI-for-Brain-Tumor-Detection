# AI for Brain Tumor Detection

Classify brain MRI slices by tumor type. The model trains on 2D slices cut from
real 3D MRI scans (NIfTI files). Classes: **glioma, meningioma, no tumor**
and pituitary once its dataset is downloaded (see `docs/datasets.md`).

This is a research/prototype project — NOT a clinical diagnostic tool.

## 1. Build the dataset from NIfTI scans

`nifti_slices.py` turns scans from several sources into JPEG slices. A class can
have more than one source, so that "which dataset?" no longer answers "which disease?":

| Class      | Sources                                                        | Sequence         |
|------------|----------------------------------------------------------------|------------------|
| glioma     | BraTS 2021 (UCSF-PDGM cases by default) + Figshare (Cheng)     | T1 post-contrast |
| meningioma | BraTS-style meningioma set + Figshare (Cheng)                  | T1 post-contrast |
| metastasis | Figshare brain metastasis NIfTI set                            | T1 post-contrast |
| pituitary  | Pituitary NET MRI dataset (Figshare), optional                 | T1 post-contrast |
| notumor    | IXI healthy controls (3 hospitals) + tumor-free BraTS slices   | T1 / T1 post-contrast |

See `docs/datasets.md` for where to get these and for more tumor types.

**Harmonized preprocessing** (`harmonize.py`, on by default). Every source gets
the same steps, so its "fingerprint" cannot identify the class:
RAS orientation, 1 mm isotropic resampling, skull stripping (`--skullstrip
hd-bet`, `synthstrip`, or a rough built-in `heuristic`; BraTS sets are already
stripped), optional N4 bias correction (`--n4`), per-volume intensity
normalization over brain voxels (`--intensity zscore` or `histmatch`), a fixed
200 mm field of view around the brain, and one fixed intensity-to-gray mapping.
The Figshare (Cheng) slices are 2D only, so they get the 2D version: 1 mm pixels,
heuristic skull strip and per-patient normalization. They also mix axial,
coronal and sagittal views, so use `--planes axial coronal sagittal` when you add
them. `--preprocessing legacy` reproduces the old per-slice scaling.

Tumor slices are picked where the segmentation mask shows the most tumor; healthy
slices come from the same brain levels. Every patient goes entirely into
`Training/` or `Testing/` (20% of patients held out), and `data_loader.py` also
splits train/val by patient. `manifest.csv` records the source of every slice.

The easiest way to run it is the Kaggle notebook `nfti-to-jpeg-conversion.ipynb`
(attach the datasets, Internet on, GPU T4 for HD-BET, Save & Run All). Its saved
output is the `data_real/` folder, which the Kaggle training notebook uses as its
input (see 3c). Or run the script directly:

```bash
pip install hd-bet h5py
python nifti_slices.py --out_dir data_real \
    --glioma_root /path/to/brats-2021 \
    --meningioma_root /path/to/meningioma \
    --figshare_root /path/to/figshare-brain-tumor-dataset \
    --download_metastasis --ixi --notumor_from_tumor_patients \
    --skullstrip hd-bet --planes axial coronal sagittal
```

Output layout (the default `--data_dir` for training and evaluation):

```
data_real/
  Training/<class>/<patientID>_z###.jpg      (_y### coronal, _x### sagittal)
  Testing/<class>/<patientID>_z###.jpg
  manifest.csv                               path, split, class, source, patient, plane
```

The older Kaggle JPEG dataset in `data/` is no longer used by default; pass
`--data_dir data` to the scripts to run on it.

## 2. Install dependencies

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install requests pandas hd-bet   # only needed for nifti_slices.py
```

## 3. Train

Train the requested ResNet50 in two phases. The default is 5 classifier-head epochs
followed by 10 fine-tuning epochs:

```bash
python train.py
```

To choose the number of epochs for each phase:

```bash
python train.py --head_epochs 5 --epochs 8
```

The head-only phase uses Adam at `1e-3`; fine-tuning unfreezes the full network
and uses Adam at `1e-5`. Each epoch prints train/validation loss and accuracy,
and the checkpoint with the best validation accuracy is kept.

Training saves `outputs/resnet50_best.pt` and `outputs/resnet50_curves.png`.

## 3b. Train EfficientNet-B0 instead

Both `train.py` and `evaluate.py` now take a `--model` flag
(`resnet50` or `efficientnet_b0`; defaults to `resnet50` so existing
commands still work unchanged):

```
python train.py --model efficientnet_b0 --head_epochs 5 --epochs 8
```

This runs the same two-phase schedule as ResNet50 (freeze the pretrained
backbone and train just the classifier head first, then unfreeze and
fine-tune the whole network at a lower learning rate). It saves to
`outputs/efficientnet_b0_best.pt` and `outputs/efficientnet_b0_curves.png`
so it won't overwrite a ResNet50 run.

Then evaluate the same way as before — the checkpoint remembers which
architecture it is, so `--model` doesn't need to be passed again:

```
python evaluate.py --checkpoint outputs/efficientnet_b0_best.pt
```

This saves `outputs/efficientnet_b0_confusion_matrix.png`.

**Note:** `hybrid_svm.py` still assumes a ResNet50 checkpoint (it references
`model.fc` directly). `grad_cam.py` supports both ResNet50 and EfficientNet-B0.

## 3c. Train both models on Kaggle (whole pipeline on Kaggle)

1. **Notebook A** `nfti-to-jpeg-conversion.ipynb`: accelerator None, Internet on,
   attach the BraTS and meningioma datasets, then *Save Version > Save & Run All*.
2. **Notebook B** `train_kaggle.ipynb`: *Add Input > Your Work > Notebooks* and pick
   notebook A, set the accelerator to GPU T4, Internet on, then *Save Version >
   Save & Run All*. It trains and tests ResNet50 and EfficientNet-B0, compares
   them and runs the shortcut checks. Everything lands in the version's
   `outputs/` folder.

After re-running notebook A, update its version in notebook B's input panel. To
re-run only the checks, attach a previous version of notebook B as an input too:
its checkpoints are reused when they were trained on the same classes.

## 3d. Train both models on Google Colab

`train_colab.ipynb` trains ResNet50 and EfficientNet-B0 one after the other on a
Colab T4 GPU. Put `data_real.zip` in `MyDrive/brain_tumor/`, open the notebook in
Colab, pick the T4 runtime and run all cells. Results are saved to
`MyDrive/brain_tumor/outputs/`; re-running after a disconnect skips any model that
already finished.

To compare models yourself, evaluate each one with `--output_csv`, then:

```bash
python compare_models.py outputs/resnet50_metrics.csv outputs/efficientnet_b0_metrics.csv
```

This prints overall and per-class results side by side and saves
`outputs/model_comparison.csv` and `outputs/model_comparison.png`.

## 4. Evaluate

```bash
python evaluate.py --checkpoint outputs/resnet50_best.pt
```

This prints accuracy, balanced accuracy, macro F1, weighted precision/recall/F1 and
the per-class report, and saves to `outputs/` (change with `--output_dir`):

| File | Contents |
|---|---|
| `resnet50_confusion_matrix.png` | counts and row-normalized matrix side by side (diagonal of the right panel = per-class recall) |
| `resnet50_confusion_matrix.csv` | raw counts, rows = true class, columns = predicted |
| `resnet50_classification_report.txt` / `.json` | sklearn per-class precision/recall/F1/support, plus balanced accuracy and macro F1 |
| `resnet50_predictions.csv` | one row per test slice: path, true, predicted, confidence |

The test set is imbalanced, so report balanced accuracy and macro F1 next to plain
accuracy: they weight every class equally, so a weak minority class (e.g. metastasis)
can't hide behind a large one.

To also save the overall and per-class metrics to a CSV file, provide its path with
`--output_csv`:

```bash
python evaluate.py --checkpoint outputs/resnet50_best.pt --output_csv outputs/resnet50_metrics.csv
```

Choose a different path or filename to keep separate evaluation results.

## 4b. Shortcut checks: is the model reading the tumor or the dataset?

`evaluate.py` also prints recall per source when `manifest.csv` exists. Then:

```bash
# Pass/fail pixel-shuffle test. Shuffled pixels keep only brightness, so every
# class should land near 1/K (25% with 4 classes). PASS = all classes within 15 points.
python shortcut_checks.py shuffle --checkpoint outputs/resnet50_best.pt --strict

# Can plain image statistics name the source or the class? Lists single-source classes.
python shortcut_checks.py source

# Leave-one-source-out: train without one source, test on it. Lower than the
# normal test accuracy, and the more honest number. One training run per source (GPU).
python loso.py --model resnet50 --head_epochs 3 --epochs 5
python loso.py --dry_run          # show which sources and classes can be tested
```

The shuffle test prints a confusion matrix on shuffled slices. A strong diagonal
(balanced accuracy above chance) means the model reads the source fingerprint. One
full column ("everything shuffled is meningioma") with balanced accuracy at chance
is a default answer for noise, which fails the per-class test but is less serious.
LOSO can only test a class on a held-out source if another source also has that
class, so single-source classes (metastasis, for now) are skipped and listed.

## 5. Compare the softmax and SVM heads

Run the hybrid comparison using the trained ResNet50 checkpoint:

```bash
python hybrid_svm.py --checkpoint outputs/resnet50_best.pt
```

It extracts 2048-dimensional ResNet50 features, fits `StandardScaler` + an RBF SVM
on the training split, and reports both classifiers on the same held-out `Testing/`
images. It saves both confusion matrices and `outputs/resnet50_svm.joblib`.

## 6. Grad-CAM heatmaps

Grid of held-out test slices per class, for both models (the same slices in each grid):

```bash
python grad_cam.py --checkpoints outputs/resnet50_best.pt outputs/efficientnet_b0_best.pt --per_class 6
```

Saves `outputs/gradcam_<model>.png` (rows = true class; title = prediction and
confidence, red when wrong) and `outputs/gradcam_<model>_stats.csv`. The script also
prints, per class, the share of the heat that falls on the black background and on
the outer edge of the brain. High shares there mean the model is looking at the
frame or skull rather than inside the brain, which is a sign of a dataset shortcut.
Use `--seed` to draw different slices. Target layers: ResNet50 `layer4[-1]`,
EfficientNet-B0 `features[-1]`.

Single slice, optionally for a chosen class:

```bash
python grad_cam.py --checkpoint outputs/resnet50_best.pt --image data_real/Testing/glioma/UCSF-PDGM-004_z071.jpg --target_class meningioma
```

Grad-CAM is a qualitative inspection tool, not evidence that the model is clinically
reliable or attending to the correct medical features.

## Project structure

```
brain_tumor_project/
  nifti_slices.py         <- converts scans from every source into patient-split JPEG slices
  harmonize.py            <- shared preprocessing: orientation, 1 mm, skull strip, intensity, framing
  shortcut_checks.py      <- pass/fail pixel-shuffle test and source test
  loso.py                 <- leave-one-source-out evaluation
  nfti-to-jpeg-conversion.ipynb <- Kaggle notebook A: runs nifti_slices.py, saves data_real/
  train_kaggle.ipynb      <- Kaggle notebook B: trains, compares and checks both models
  data_real/            <- generated slices (not included)
  data_loader.py         <- dataset class, transforms, train/val split
  model.py                <- pretrained ResNet50 construction
  train.py                <- training loop, saves checkpoints + curves
  train_colab.ipynb       <- trains and compares both models on a Colab GPU
  compare_models.py       <- side-by-side results for several models
  evaluate.py              <- metrics: accuracy, balanced acc, macro F1, per-class report, confusion matrix
  hybrid_svm.py            <- compares softmax and ResNet50-feature SVM classifiers
  grad_cam.py              <- Grad-CAM grids for ResNet50 / EfficientNet-B0
  requirements.txt
  outputs/                <- checkpoints, plots, results land here
```

## Notes on limitations (for your write-up)

- Public dataset of unknown provenance/scanner variability — real clinical deployment
  would need multi-site data and radiologist-verified labels.
- No external validation set from a different institution/scanner.
- Class imbalance should be checked and reported (see `data_loader.py`'s
  `print_class_distribution` helper).
- 2D slice classification ignores 3D spatial context that a radiologist would use.
- Tumor classes are T1 post-contrast while IXI healthy controls are plain T1, and
  harmonization cannot remove a contrast difference. `--notumor_from_tumor_patients`
  adds post-contrast notumor slices from the BraTS scanners; `--sequence t1` uses
  native T1 for the BraTS classes instead (tumors are harder to see). Compare the
  shuffle test and LOSO with and without them.
- Metastasis still comes from one source (Figshare), so it can still be recognised
  by its dataset. A second metastasis source (e.g. BraTS-METS) is needed to fix
  that and to test it with LOSO.
- This is explicitly a research/prototype tool, not a diagnostic system.
