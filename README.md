# Bearing Fault Detection with Healthy-Only Deep Anomaly Detection

**CENG418 Course Project**

This project detects rolling-bearing faults from motor **vibration** and **phase-current** signals using methods that are trained **only on healthy bearing data**. No faulty data is used for training. A fault shows up as an anomaly: the signal differs from what the models learned as "normal".

Data: [Paderborn University Bearing Dataset (KAt-DataCenter)](https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter), downloaded through Kaggle (`dippatel03/paderborn-db`).

![Example decisions](ornek_kararlar.png)

---

## Highlights

- **Multi-band envelope spectrum features:** 4 resonance bands (2.5–4.5, 4.5–8, 8–14, 14–24 kHz) × 40 frequency bands of 10 Hz (10–410 Hz) = **160 features per window**.
- **Level-invariant normalization:** each squared envelope is divided by its window mean, and the 25th-percentile noise floor is subtracted in each resonance band. This removes a ~6.4 dB measurement-level offset between healthy bearings.
- **Seven anomaly detectors compared:** z-distance, Isolation Forest, Dense AE, 1D-CNN AE, Denoising AE, β-VAE and Deep SVDD.
- **Strict evaluation protocol:** files are split at file boundaries (no window leakage), thresholds come only from healthy validation data, and the final test faults were evaluated **once**, with 3 seeds.
- **Deployable model package:** a saved Dense AE with a combined anomaly score that labels a raw `.mat` measurement as `HEALTHY` (`SAĞLAM`) or `FAULTY` (`ARIZALI`).

---

## Repository Structure

```
ceng418_proje/
├── Colab Notebooks/
│   ├── 01_veri_analizi_ve_oznitelik.ipynb   # Part 1: data analysis & feature extraction
│   ├── 02_modeller_ve_degerlendirme.ipynb   # Part 2: deep learning models & evaluation
│   ├── 03_model_kaydet_ve_kullan.ipynb      # Part 3: train, save & use the final model
│   ├── deneme_tanıma.ipynb                  # Early scratch notebook (dataset exploration)
│   └── kodlayici_savedmodel/                # Encoder exported in TensorFlow SavedModel format
├── model_paketi/                            # Final deployable model package
│   ├── otokodlayici.keras                   # Full autoencoder (160 → hidden → 6 → hidden → 160)
│   ├── kodlayici.keras                      # Encoder (160 → hidden → 6)
│   ├── istatistikler.npz                    # Scaling stats, latent mean, inverse covariance, score medians
│   └── ayarlar.json                         # Signal-processing settings & decision thresholds
├── faz1_ayarlar.json                        # Phase 1 settings + per-file window counts
├── zarf_oznitelikleri_*.npz                 # Extracted envelope features (per channel / window size)
├── son_degerlendirme_*.csv                  # Final evaluation results (raw, per seed & bearing)
└── *.png                                    # Figures (learning curves, latent space, comparisons)
```

> The code, comments and variable names are in Turkish. Some common terms: *rulman* = bearing, *sağlam* = healthy, *arızalı* = faulty, *öznitelik* = feature, *zarf* = envelope, *eşik* = threshold, *tohum* = seed, *eğitim* = training, *doğrulama* = validation.

---

## Dataset & Experimental Setup

- **Operating condition:** `N15_M07_F10` (1500 rpm, 0.7 Nm load torque, 1000 N radial force)
- **Sampling rate:** 64 kHz (vibration and current)
- **Channels:** `vibration_1`, `phase_current_1`
- **Window:** 32768 samples (512 ms, ~1.95 Hz resolution), 75% overlap (step 8192)

| Role | Bearings | Use |
|---|---|---|
| Training | K001–K004 | The only data used to train the models (first 16 files for training, last 4 for validation) |
| Unseen healthy | K005, K006 | False-alarm measurement |
| Development faults | KA01 (outer, artificial), KI01 (inner, artificial) | Used for feature and model design decisions |
| Final test faults | KA03, KI03, KA04, KA15, KI04, KI14 | Evaluated **only once**, in Part 2 |

---

## Pipeline

### Part 1: Data Analysis & Feature Extraction (`01_...ipynb`)
1. Reads channels by **name** from the Paderborn `.mat` files.
2. Exploratory analysis: time and frequency domain, Welch spectra, the healthy "normal band", why kurtosis alone is not enough, envelope spectra with BPFO and shaft-frequency harmonics, and the choice of window length.
3. Extracts 160-dimensional normalized squared-envelope features for both channels and all bearings, and saves them as `.npz` files together with `faz1_ayarlar.json`.

### Part 2: Models & Evaluation (`02_...ipynb`)
| Method | Type | Anomaly score |
|---|---|---|
| z-distance | Statistical baseline | RMS z-score from the training mean |
| Isolation Forest | Classical ML baseline | Tree-based isolation score |
| Dense AE | MLP autoencoder | Reconstruction MSE / latent Mahalanobis / combined |
| 1D-CNN AE | Convolutional autoencoder | Same three scores on the `(40, 4)` spectrum tensor |
| Denoising AE | Gaussian-noise (σ = 0.15) AE | Same three scores |
| β-VAE | Variational autoencoder | ELBO / latent Mahalanobis / combined |
| Deep SVDD | One-class hypersphere | Squared distance to center `c` |

The **combined** score joins the top-10% band reconstruction error, the mean MSE and a regularized latent Mahalanobis distance.

Thresholds:
- **Window-level:** 99th percentile of the healthy validation scores.
- **File-level:** `max(1.15 × p99, mean + 3·std)` of the healthy validation file scores.

Metrics: window-level and file-level AUC, detection rate and false-alarm rate.

### Part 3: Save & Use the Model (`03_...ipynb`)
Trains the final **Dense AE + combined score** fully deterministically and saves it to `model_paketi/`. The `ArizaDedektoru` class loads the package and classifies a raw `.mat` file as **FAULTY** if either condition holds:
- `file_score > ESIK_DOSYA` (catches sustained or mild faults), or
- more than 10% of the windows exceed `ESIK_PENCERE` (catches impulsive faults).

---

## Results

Mean over the 6 unseen test faults and 3 seeds (from `son_degerlendirme_*.csv`).

### Vibration (`vibration_1`)

| Method | Window AUC | File AUC | Window detection % | Window false alarm % | File false alarm % |
|---|---|---|---|---|---|
| z-distance | **0.996** | **1.000** | **90.9** | **0.09** | **0.0** |
| VAE (ELBO) | 0.991 | 1.000 | 87.8 | 0.77 | 23.3 |
| Dense AE (reconstruction) | 0.989 | 1.000 | 88.1 | 1.07 | 10.0 |
| 1D-CNN AE (reconstruction) | 0.987 | 1.000 | 84.6 | 0.80 | 10.8 |
| Isolation Forest | 0.985 | 1.000 | 76.2 | 0.54 | 0.0 |
| Dense AE (combined) | 0.984 | 1.000 | 81.9 | 0.83 | 20.0 |
| Deep SVDD | 0.909 | 0.374 | 69.3 | 2.59 | 22.5 |

### Phase current (`phase_current_1`)

With the same features, the current signal separates faults much less well: the best file-level AUC is about **0.93** (1D-CNN AE / Dense AE), and the window-level AUCs are below 0.5 for most methods.

### Takeaways
- With well-designed, level-normalized envelope features, vibration-based detection of the unseen faults is almost perfect. Even the simple **z-distance baseline** is very competitive.
- The autoencoders reach the same file-level AUC, but their file-level false-alarm rates on unseen healthy bearings are higher.
- Latent-Mahalanobis scores alone are weaker than reconstruction-based scores.
- Vibration is clearly a better fault indicator than motor current in this setup.

| | |
|---|---|
| ![Vibration comparison](son_karsilastirma_vibration_1.png) | ![Vibration vs current](karsilastirma_titresim_vs_akim.png) |
| ![Latent space](gizli_uzay_vibration_1.png) | ![Learning curves](ogrenme_egrileri_vibration_1.png) |

---

## Getting Started

### Requirements
Developed with Python 3.14 and the following packages:

```
tensorflow>=2.22
keras>=3.16
numpy
scipy
scikit-learn
pandas
matplotlib
kagglehub
```

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install tensorflow keras numpy scipy scikit-learn pandas matplotlib kagglehub jupyter
```

### Running
1. **Part 1:** open `Colab Notebooks/01_veri_analizi_ve_oznitelik.ipynb` and run all cells. It downloads the dataset (**~9 GB**) through `kagglehub`, so a Kaggle account or API token may be required. If you only need the feature files, run sections 1, 2 and 8.
2. **Part 2:** run `02_modeller_ve_degerlendirme.ipynb` with `KANAL = "vibration_1"`. Then set `KANAL = "phase_current_1"` and run sections 1–4, 5.1 and 7 again. Section 8 compares the two channels.
3. **Part 3:** run `03_model_kaydet_ve_kullan.ipynb`. Set `YENIDEN_EGIT = False` to load the existing `model_paketi/` without retraining.

All outputs are written to the project root (`KAYIT_KLASORU`). Google Drive is not needed.

### Using the saved model
```python
dedektor = ArizaDedektoru("model_paketi")          # class defined in notebook 03
sonuc = dedektor.dosyayi_incele("path/to/N15_M07_F10_KA15_1.mat")
print(sonuc["karar"])                               # "SAĞLAM" (healthy) or "ARIZALI" (faulty)
```

---

## Reproducibility
- Fixed seeds (`42, 1, 7`), `TF_DETERMINISTIC_OPS=1`, `enable_op_determinism()` and `clear_session()` before each model.
- Scaling statistics and thresholds are computed **only** from healthy training and validation data.
- The final test faults were never used for feature design, architecture design or threshold tuning.

## Reference
C. Lessmeier, J. K. Kimotho, D. Zimmer, W. Sextro, "Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification," *PHM Society European Conference*, 2016.
