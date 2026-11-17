# 3D MRI sources for more tumor classes

Candidate NIfTI/DICOM datasets to grow the real-scan training set beyond glioma,
meningioma and no tumor. Researched October 2026; check each license before use.

## Pituitary

| Dataset | Patients | Scans | Masks | Access | Fit |
|---|---|---|---|---|---|
| [Pituitary NET MRI dataset](https://www.nature.com/articles/s41597-024-04218-8) (Figshare `10.6084/m9.figshare.27894084`) | 136 | Whole-brain T1 post-contrast (+T2 for most), NIfTI, resampled to 0.5 mm | Tumour + gland mask, carotid mask | Open download; article CC BY 4.0, check the Figshare record's own license | **Best fit.** Supported now via `nifti_slices.py --pituitary_root` |
| [Pituitary adenoma multimodal MRI](https://github.com/DrMartinCerny/pituitary_adenoma_multimodal_MRI_dataset) ([OpenNeuro ds006248](https://openneuro.org/datasets/ds006248)) | 50 | Up to 10 sequences, BIDS NIfTI, includes coronal T1 post-contrast | Tumour, gland, carotids, optic chiasm | Open, CC BY-NC 4.0 | Good second source. Coronal acquisition, so slices need to be resliced to axial or taken as coronal |
| [Pituitary Adenoma MRI Segmentation](https://ieee-dataport.org/documents/pituitary-adenoma-mri-segmentation-dataset) (IEEE DataPort) | 55 | 3D T1 post-contrast | Binary tumour mask | Needs an IEEE DataPort subscription | Only if you already have access |

Together the first two give about 186 pituitary patients, below the 400 per class
cap used for the other classes. Lower `--max_patients` for the other classes or
weight the loss if pituitary ends up much smaller.

Pituitary tumors are small and sit at the skull base, so `pick_tumor_slices` will
choose low axial slices. Check the preview grid in the Kaggle notebook.

## BRISC 2025 (current pituitary source)

Kaggle `briscdataset/brisc2025`: 6,000 2D T1 post-contrast JPEG slices (5,000 train / 1,000 test),
four classes, axial/coronal/sagittal, with the dataset's own train/test split. Run
`nifti_slices.py --brisc_root <folder>` (`--brisc_classes` picks classes, default pituitary).

- **No patient IDs.** Every image is its own group, so patient-level splitting and bootstrap
  resampled by patient are not possible for BRISC rows. Report pituitary results as image-level.
- **Train/test overlap.** An independent audit found 104 pixel-identical train/test images in the
  published split; `process_brisc` drops any Training image identical to a Testing image.
  Near-duplicates are not detected.
- **Single source.** With pituitary only, BRISC's look identifies pituitary. Pass all four classes
  (`--brisc_classes glioma meningioma pituitary notumor`) or add Pituitary NET (`--pituitary_root`).
- **Pixel size is assumed** (0.49 mm at 512 px, `--brisc_pixel_mm`); BRISC does not publish it.

BraTS 2021 from Kaggle `dschettler8845/brats-2021-task1` may be packaged as `.tar`; `nifti_slices.py`
extracts only the T1/T1ce/seg volumes it needs.

## Other tumor types

| Type | Dataset | Patients | Scans | Access |
|---|---|---|---|---|
| Brain metastases | [BraTS-METS 2025](https://arxiv.org/pdf/2504.12527) | ~1,300 training | T1, T1 post-contrast, FLAIR; NIfTI, skull-stripped, BraTS layout | Synapse account + data use terms ([page](https://www.synapse.org/Synapse:syn64153130/wiki/631048)) |
| Pediatric glioma | [BraTS-PEDs](https://arxiv.org/pdf/2404.15009) | a few hundred | BraTS layout | Synapse, same process as BraTS-METS |
| Vestibular schwannoma | [Vestibular-Schwannoma-SEG](https://portal.imaging.datacommons.cancer.gov/collections/vestibular_schwannoma_seg) (TCIA/IDC) | 242 | T1 post-contrast + T2, DICOM with RTSTRUCT contours | `pip install idc-index && idc download vestibular_schwannoma_seg`; needs DICOM-to-NIfTI conversion first |

BraTS-METS and BraTS-PEDs use the same folder layout as BraTS 2021, so
`process_brats` reads them with no code change (point a new `--*_root` flag at the
folder). Pediatric glioma is still glioma, so it would add data to that class
rather than creating a new one.

## Second sources for each class (to break class = dataset)

| Class | Current source | Second source | Status |
|---|---|---|---|
| glioma | BraTS 2021 / UCSF-PDGM | Figshare brain tumor dataset (Cheng), Kaggle `ashkhagan/figshare-brain-tumor-dataset`; or `--all_brats` for other BraTS sites | Supported: `--figshare_root` |
| meningioma | BraTS-style MEN | Figshare brain tumor dataset (Cheng) | Supported: `--figshare_root` |
| metastasis | Figshare metastasis set | BraTS-METS 2025 (Synapse, BraTS layout) | Needs download + a `--*_root` flag; until then metastasis is single-source |
| notumor | IXI (Guys, HH, IOP) | Tumor-free slices from BraTS patients | Supported: `--notumor_from_tumor_patients` |

The Figshare (Cheng) set is 2D slices, not volumes, in all three planes. Slice the
3D sources in all three planes too (`--planes axial coronal sagittal`) so the view
is not a giveaway.

## Watch out for scan-type shortcuts

Each class coming from a different dataset means each class also has its own
scanner, sequence and preprocessing. BraTS-style sets are skull-stripped and
resampled to 1 mm. IXI and the pituitary sets keep the skull and use other
resolutions. A model can reach high accuracy by recognising those differences
instead of the tumor. Ways to reduce this:

- Skull-strip every non-BraTS volume before slicing (`nifti_slices.py --skullstrip
  hd-bet`, or `synthstrip`), so all classes look alike outside the brain. This is
  now part of the harmonized preprocessing in `harmonize.py`.
- Run `shortcut_checks.py shuffle` (pass/fail) and `loso.py` after every rebuild.
- Use `--notumor_from_tumor_patients` so some notumor slices come from the same
  scanners as the tumor classes.
- Look at Grad-CAM on test slices: heatmaps on the skull or background mean
  the model has found a shortcut.
