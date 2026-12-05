# ECG INTELLIGENCE

**Noise-Aware ECG Denoising and Multi-Class Arrhythmia Detection Using 1D U-Net and CNN-BiLSTM-Attention with Uncertainty Estimation**

> **Disclaimer:** This application is an educational and research prototype. It is not a medical diagnostic device. Its predictions should not be used to diagnose, treat, or make clinical decisions. Consult a qualified healthcare professional for medical evaluation.

---

## Key Features

- **Real ECG Ingestion & Validation:** Supports `.csv`, `.txt`, and **WFDB** records (`.hea` + `.dat` + optional `.atr`), with column/channel selection, segment slicing, missing-value interpolation, and a clearly labeled synthetic demo option.
- **Non-Destructive Preprocessing:** Preserves the original uploaded ECG while performing polyphase resampling (360 Hz), normalization (`zscore`, `minmax`, `robust`), fixed windowing, and Welch PSD spectral noise analysis (baseline wander, 50/60 Hz powerline, >40 Hz muscle noise).
- **1D U-Net Deep Learning Denoiser:** PyTorch 1D U-Net with encoder-decoder skip connections trained on MIT-BIH paired clean/noisy waveforms using composite MSE + L1 + Cosine Waveform Similarity loss.
- **5-Class AAMI Arrhythmia Detection (CNN-BiLSTM-Attention):** Patient-wise MIT-BIH dataset partitioning (`N`, `S`, `V`, `F`, `Q`) with beat-centered R-peak segmentation, 1D CNN feature extraction, 2-layer BiLSTM, and trainable temporal attention.
- **Monte Carlo Dropout Uncertainty Estimation:** Multiple stochastic forward passes (`T >= 20`) computing mean probabilities, predictive variance, predictive entropy $H(p)$, mutual information, prediction stability, uncertainty bands (`LOW` / `MODERATE` / `HIGH`), and calibration ECE.
- **Interactive Biomedical Dashboard & PDF Reports:** 9-page dark/light Streamlit dashboard with Plotly charts and ReportLab downloadable PDF reports.

---

## Project Structure

```text
ecg_intelligence/
├── app.py
├── config.yaml
├── requirements.txt
├── README.md
├── models/
│   ├── unet_1d.py
│   ├── cnn_bilstm_attention.py
│   └── uncertainty.py
├── preprocessing/
│   ├── signal_preprocessing.py
│   ├── noise_generation.py
│   ├── ecg_segmentation.py
│   └── label_mapping.py
├── training/
│   ├── download_dataset.py
│   ├── prepare_dataset.py
│   ├── train_unet.py
│   ├── train_classifier.py
│   └── evaluate.py
├── inference/
│   ├── denoise.py
│   ├── classify.py
│   └── analysis_pipeline.py
├── dashboard/
│   ├── theme.py
│   ├── home.py
│   ├── upload.py
│   ├── preprocessing.py
│   ├── denoising.py
│   ├── classification.py
│   ├── uncertainty.py
│   ├── performance.py
│   ├── reports.py
│   └── about.py
├── utils/
│   ├── helpers.py
│   ├── metrics.py
│   ├── plotting.py
│   └── pdf_generator.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
├── saved_models/
├── outputs/
│   ├── reports/
│   └── plots/
└── tests/
    ├── test_preprocessing.py
    ├── test_models.py
    └── test_pipeline.py
```

---

## Windows Installation & Setup

### 1. Create and Activate Virtual Environment

```powershell
cd ecg_intelligence
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

**CPU Installation (Standard Windows Laptop):**
```powershell
pip install -r requirements.txt
```

**Optional CUDA Installation (NVIDIA GPU):**
Install the CUDA-enabled PyTorch wheel matching your CUDA driver first (see https://pytorch.org/get-started/locally/), then install remaining packages:
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## Training, Evaluation & Execution Commands

### 3. Download MIT-BIH Arrhythmia Database (PhysioNet `mitdb`)
```powershell
python -m training.download_dataset
```

### 4. Prepare Patient-Wise Datasets (`quick` or `full` profile)
```powershell
python -m training.prepare_dataset --profile quick
# Or for full training:
# python -m training.prepare_dataset --profile full
```

### 5. Train the 1D U-Net Denoiser
```powershell
python -m training.train_unet --profile quick
# Resume from checkpoint if interrupted:
# python -m training.train_unet --profile full --resume
```

### 6. Train the CNN-BiLSTM-Attention Classifier
```powershell
python -m training.train_classifier --profile quick
```

### 7. Evaluate Both Models on the Untouched Test Partition
```powershell
python -m training.evaluate --profile quick --mc-passes 20
```

### 8. Run Automated Tests
```powershell
pytest -v
```

### 9. Launch the Streamlit Application
```powershell
streamlit run app.py
```

