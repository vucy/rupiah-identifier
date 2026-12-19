# Sistem Identifikasi Jumlah Nominal Uang Kertas Rupiah Berdasarkan Citra

## Stage 1 — Inisialisasi Proyek

### Persyaratan
- Python 3.10 atau lebih baru
- pip
- Windows, Linux, atau macOS

### Instalasi (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Instalasi (Linux/macOS)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Verifikasi
```bash
python -m pytest -q
python main.py
```

Dependensi dikunci pada `requirements.txt`. Kompatibilitas versi harus diverifikasi pada environment target ketika instalasi dilakukan. Tahap ini belum memuat dataset, pipeline computer vision, classifier, atau GUI.

## Struktur proyek
```text
rupiah_identifier/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── config/
├── data/{raw,processed,splits,manifests}/
├── models/{svm_model,feature_scaler}/
├── src/
├── scripts/
├── tests/{unit,integration}/
└── artifacts/{evaluation,confusion_matrix,logs}/
```

## Tahapan
Implementasi mengikuti urutan eksekusi dalam spesifikasi proyek. Dataset mentah ditempatkan di `data/raw/` dan tidak dimodifikasi.


## Stage 3 — Dataset Preparation dan Splitting

Dataset mentah hasil ekstraksi tetap tidak dimodifikasi. Jalankan dari root proyek:

```powershell
python scripts/prepare_dataset.py --dataset-root "D:\DATASET\Indonesia Bank Notes Dataset.v4i.yolov11"
```

Script akan:
- memvalidasi pasangan gambar dan label YOLO serta rentang class ID 0–6;
- menghapus duplikasi gambar identik dari hasil split (label berbeda untuk gambar identik menyebabkan proses dihentikan);
- mengelompokkan variasi Roboflow berdasarkan nama sumber sebelum suffix `.rf.<hash>`;
- membagi source group ke train/valid/test dengan target 70:15:15 dan seed default 42;
- memastikan seluruh tujuh kelas hadir di setiap subset; jika tidak memungkinkan, proses dihentikan dan alasan dilaporkan;
- menyalin hasil ke `data/splits/` dan menulis `data/manifests/split_manifest.json`.

Jika output sudah ada, script menolak menimpa data. Setelah memeriksa output lama, jalankan ulang dengan `--overwrite`. Nama sumber yang dikelompokkan dari filename merupakan heuristik, bukan bukti lineage augmentasi.

Verifikasi unit test Stage 3:

```powershell
python -m pytest tests/unit/test_stage3_dataset_preparation.py -q
```

## Stage 4 — Image Preprocessing

Modul `src/input/image_loader.py` menyediakan `load_image(path)` untuk membaca file lokal menjadi array BGR `uint8`, termasuk path Unicode di Windows. Modul `src/preprocessing/image_preprocessor.py` menyediakan fungsi `preprocess_image()` untuk preprocessing array citra.

Kontrak hasil:
- `image_bgr`: citra BGR hasil konversi/denoising, mempertahankan informasi warna untuk ekstraksi fitur.
- `gray`: citra grayscale yang dinormalisasi untuk proses segmentasi.
- `original_width`, `original_height`: dimensi input.
- `width`, `height`, `scale`: geometri hasil preprocessing.

Perilaku:
- `load_image()` hanya menerima ekstensi yang terdaftar di `config/settings.py`, menolak file hilang/kosong/corrupt, dan tidak menulis ke file sumber.
- Preprocessor menerima NumPy `uint8` grayscale 2D atau BGR 3-channel.
- Menolak input kosong, resolusi di bawah 32×32, tipe data selain `uint8`, dan channel yang tidak didukung.
- Resize hanya memperkecil gambar yang melewati batas 1280×960; rasio aspek dipertahankan dan gambar kecil tidak di-upscale.
- Denoising menggunakan median blur 3×3.
- Normalisasi min-max diterapkan pada grayscale, bukan tiap kanal warna BGR, agar informasi warna tidak dirusak oleh normalisasi kanal independen.
- Input tidak dimodifikasi. Preprocessing bersifat deterministik untuk input dan konfigurasi yang sama.
- `data/raw/` tidak dibaca atau ditulis oleh modul ini; fungsi bekerja pada array yang diberikan pemanggil.

Pengujian Stage 4:

```powershell
python -m pytest tests/unit/test_preprocessing.py -q
python -m pytest -q
```

Batasan: normalisasi min-max dapat memperkuat noise pada citra yang sangat gelap atau kontras rendah. Parameter preprocessing perlu dievaluasi pada validation set pada tahap berikutnya; jangan menyesuaikannya berdasarkan test set.

## Stage 5 — Object Detection dan Segmentation

Modul `src/detection/object_segmenter.py` menyediakan `segment_banknotes(image_bgr, gray, config)` untuk menghasilkan kandidat area uang kertas menggunakan OpenCV klasik. Modul menerima pasangan citra BGR dan grayscale dari hasil Stage 4; kedua citra harus memiliki dimensi sama dan bertipe `uint8`.

Pipeline Stage 5:
1. Otsu thresholding diuji pada dua polaritas (foreground terang dan gelap).
2. Morphological closing/opening membersihkan celah kecil dan noise.
3. Distance transform dan connected components membangun marker.
4. Marker-controlled watershed mencoba memisahkan foreground yang saling bersentuhan.
5. Contour extraction dan filter geometri menghasilkan bounding box kandidat.
6. Bounding box kandidat digambar pada `visualization_bgr`.

Kontrak hasil `SegmentationResult`:
- `foreground_mask`: mask biner `uint8` dengan nilai 0 atau 255.
- `watershed_labels`: label marker hasil watershed.
- `objects`: tuple `DetectedObject` berisi koordinat bounding box, luas, rasio luas, aspect ratio, dan centroid.
- `visualization_bgr`: salinan citra BGR dengan bounding box kandidat.
- `threshold_value` dan `polarity`: nilai threshold Otsu dan polaritas terpilih.

Contoh penggunaan:

```python
from src.input.image_loader import load_image
from src.preprocessing.image_preprocessor import preprocess_image
from src.detection.object_segmenter import segment_banknotes

raw_image = load_image("data/samples/sample.jpg")
preprocessed = preprocess_image(raw_image)
result = segment_banknotes(preprocessed.image_bgr, preprocessed.gray)
print(f"Jumlah kandidat: {len(result.objects)}")
```

Verifikasi:

```powershell
python -m pytest tests/unit/test_object_segmentation.py -v
python -m pytest -q
```

Batasan dan interpretasi:
- Output adalah kandidat objek, bukan klasifikasi nominal dan bukan jaminan setiap kandidat merupakan uang kertas.
- Watershed tidak selalu memisahkan uang yang bertumpuk/bersentuhan; hasilnya bergantung pada kontras, pencahayaan, latar, dan parameter morfologi.
- Filter geometri bersifat heuristik dan perlu dievaluasi pada validation set pada tahap evaluasi berikutnya. Jangan menyetel parameter berdasarkan test set.
- Anotasi YOLO dari dataset tetap digunakan sebagai ground truth/ROI evaluasi, bukan sebagai model detector runtime.
- Modul ini tidak mengubah file dataset mentah dan tidak menambah dependency di luar OpenCV dan NumPy.


## Stage 6 — ROI Extraction

Modul `src/roi/roi_extractor.py` menyediakan `extract_rois(image_bgr, segmentation, config)` untuk memotong kandidat berdasarkan bounding box Stage 5. ROI BGR dan mask disimpan terpisah; citra dinormalisasi ke 256×128 dengan mempertahankan aspect ratio dan padding. Koordinat bounding box tetap mengacu pada citra hasil preprocessing. Kandidat di bawah dimensi minimum atau tanpa foreground mask dilewati; bounding box invalid/out-of-bounds menyebabkan error eksplisit.

Verifikasi:

```powershell
python -m pytest tests/unit/test_roi_extraction.py -v
python -m pytest -v
```

## Stage 7 — Feature Extraction

Modul `src/features/` mengekstrak fitur dari `ROIResult` yang dihasilkan Stage 6. Fungsi utama: `extract_features(roi)` dan `extract_features_batch(rois)`. Vektor gabungan bertipe `float32` dengan 3.830 elemen dan urutan tetap:

| Kelompok fitur | Dimensi | Metode |
|---|---:|---|
| Warna | 24 | Histogram HSV, 8 bin per kanal, L1-normalized dan menggunakan foreground mask |
| Bentuk | 8 | Rasio area, aspect ratio, contour area, extent, solidity, perimeter ternormalisasi, circularity, equivalent diameter |
| Tekstur | 18 | GLCM 16 level, 3 arah, properties contrast, dissimilarity, homogeneity, energy, correlation, ASM |
| HOG | 3.780 | OpenCV HOG, window 128×64, block 16×16, stride 8×8, cell 8×8, 9 bins |
| **Total** | **3.830** | |

`get_feature_names()` mengembalikan urutan nama fitur kanonis. `get_feature_metadata()` menghasilkan konfigurasi, jumlah fitur, nama fitur, dan SHA-256 schema fingerprint untuk disimpan bersama model. Batch extraction mempertahankan urutan ROI dan gagal secara eksplisit jika batch kosong atau ada ROI invalid.

Verifikasi:

```powershell
python -m pytest tests/unit/test_features.py -v
python -m pytest -v
```

Catatan: histogram HSV dan GLCM dihitung hanya pada pasangan/piksel foreground. HOG menggunakan ROI ternormalisasi dengan mask diterapkan sebelum perhitungan. Scaling fitur belum dilakukan pada tahap ini; StandardScaler harus di-fit hanya pada data train dan dipasang dalam pipeline classifier pada Stage 8. Dimensi dan konfigurasi fitur harus identik saat training dan inference.


## Stage 8 — SVM Model Training

Modul `src/classification/svm_trainer.py` menyediakan `train_and_select_model(X_train, y_train, X_valid, y_valid, ...)`. Input berupa matriks fitur 2D dan label YOLO class ID integer 0–6. Train dan validation wajib mencakup tujuh kelas dan memiliki jumlah kolom fitur yang sama. Fitur harus finite; label dan fitur invalid ditolak sebelum training.

Pipeline kandidat membandingkan kernel RBF dan Linear untuk `C=(0.1, 1.0, 10.0)`, menggunakan `class_weight=balanced`. `StandardScaler` berada di dalam sklearn Pipeline sehingga mean/scale hanya dipelajari dari train. Pemilihan model memakai validation macro-F1 sebagai metrik utama, kemudian accuracy dan balanced accuracy sebagai tie-break. Test set tidak diterima oleh API training ini dan tetap dikunci untuk evaluasi akhir. `probability=False`; decision score bukan probabilitas.

Contoh pemanggilan setelah matriks fitur train/validation tersedia:

```python
from src.classification import train_and_select_model
from src.features import get_feature_metadata

result = train_and_select_model(
    X_train, y_train, X_valid, y_valid,
    feature_metadata=get_feature_metadata(),
)
print(result.summary())
```

Secara default bundle disimpan ke `models/svm_model/rupiah_svm_pipeline.joblib`. Bundle mencakup pipeline scaler+SVM, class mapping, feature metadata/fingerprint, konfigurasi kandidat, metrik validation, dan versi scikit-learn. Penyimpanan menggunakan file sementara dan atomic replace. Muat artifact menggunakan `load_trained_bundle()`; hanya muat file model yang dipercaya karena joblib menggunakan Python pickle.

Verifikasi:

```powershell
python -m pytest tests/unit/test_svm_training.py -v
python -m pytest -v
```

Batasan tahap ini: modul training menerima matriks fitur yang telah diekstrak; pembuatan dataset fitur dari gambar/label dan pengaitan ROI dengan ground-truth akan ditangani pada integrasi pipeline berikutnya. Metrik dari synthetic unit test hanya memverifikasi mekanisme trainer, bukan performa pada dataset Rupiah.

## Stage 9 — Classification Evaluation

`src/evaluation/classification_evaluator.py` mengevaluasi estimator yang sudah dibekukan pada `X_test` dan `y_test`. Evaluator tidak melakukan `fit`, tuning, kalibrasi, atau perubahan model. Test split harus mencakup ketujuh class ID dan fitur harus finite serta sesuai jumlah fitur model.

Contoh pemakaian setelah matriks fitur test tersedia:

```python
from joblib import load
from src.evaluation import evaluate_classifier

bundle = load("models/svm_model/rupiah_svm_pipeline.joblib")
result = evaluate_classifier(
    bundle["pipeline"],
    X_test,
    y_test,
    output_dir="artifacts/evaluation",
)
print(result.summary())
```

Evaluator menghasilkan accuracy, macro precision/recall/F1, weighted F1, balanced accuracy, metrik per kelas, serta confusion matrix. Report JSON disimpan di `artifacts/evaluation/classification_report.json`, sedangkan confusion matrix CSV disimpan di `artifacts/confusion_matrix/confusion_matrix.csv`. Target acceptance accuracy dan macro-F1 masing-masing 0.90; status target dilaporkan, tidak dipaksakan atau diasumsikan tercapai.

**Batasan Stage 9:** evaluator sudah tersedia dan diuji dengan estimator sintetis, tetapi belum ada klaim metrik test-set dataset Rupiah. Matriks fitur berlabel dari dataset asli harus dibangun melalui integrasi dataset → preprocessing → segmentation/ROI → feature extraction, lalu model Stage 8 harus dilatih dari train/validation asli. Setelah itu evaluator dapat dijalankan pada test split yang terkunci. Jangan menggunakan test set untuk pemilihan model atau threshold.

## Stage 10 — Prediction validation

After training the SVM bundle, calibrate the unknown-rejection threshold using
**validation features only**. Do not pass test features or test labels to this
step. The SVC `decision_function` output is a margin score, not a probability.

```python
from src.classification import (
    calibrate_rejection_threshold,
    load_calibration,
    load_trained_bundle,
    predict_validated,
)

calibrate_rejection_threshold(
    "models/svm_model/rupiah_svm_pipeline.joblib",
    X_valid,
    y_valid,
    output_path="models/svm_model/prediction_calibration.json",
)
bundle = load_trained_bundle("models/svm_model/rupiah_svm_pipeline.joblib")
calibration = load_calibration(
    "models/svm_model/prediction_calibration.json",
    "models/svm_model/rupiah_svm_pipeline.joblib",
)
predictions = predict_validated(bundle["pipeline"], X_inference, calibration)
```

Predictions below the calibrated maximum one-vs-rest decision-score threshold
are returned as unrecognized (`class_id=None`, `nominal=None`). The calibration
file is fingerprint-bound to the exact fitted pipeline. Never interpret decision
scores as probabilities. Unknown objects are not assigned a denomination.

## Stage 11 — Nominal Aggregation

`src/calculation/nominal_aggregator.py` menyediakan `aggregate_nominals(predictions)` untuk menghitung jumlah lembar dan total Rupiah dari hasil `ValidatedPrediction` Stage 10. Perhitungan menggunakan integer Rupiah, mempertahankan tujuh nominal dalam urutan kanonis, dan mengecualikan prediksi unknown yang secara eksplisit memiliki `recognized=False`, `class_id=None`, serta `nominal=None`. Record recognized wajib memiliki pasangan class ID dan nominal yang cocok dengan `config/class_labels.py`; data tidak konsisten ditolak.

Contoh:

```python
from src.calculation import aggregate_nominals

result = aggregate_nominals(validated_predictions)
print(result.summary())
print(result.to_dict())
```

`AggregationResult` menyediakan rincian per nominal, jumlah lembar dikenali, total nominal, dan jumlah objek unknown. Input kosong menghasilkan total nol. Modul tidak mengubah prediksi, classifier, atau artifact model.

Verifikasi:

```powershell
python -m pytest tests/unit/test_nominal_aggregation.py -v
python -m pytest -v
```


## Stage 14 — Integrasi Pipeline

### 1. Persiapkan split dataset
Pastikan hasil Stage 3 memiliki struktur:
```text
data/splits/
├── train/{images,labels}/
├── valid/{images,labels}/
└── test/{images,labels}/
```
Setiap gambar harus memiliki file label YOLO dengan nama stem yang sama.

### 2. Training model dan calibration
Jalankan dari root proyek:
```powershell
python scripts/train_model.py
```
Script membentuk ROI berlabel dari anotasi YOLO pada train dan validation, mengekstrak 3.830 fitur, memilih SVM berdasarkan validation Macro-F1, lalu mengkalibrasi rejection threshold menggunakan validation saja. Test split tidak dibaca pada tahap ini.

Artifact:
- `models/svm_model/rupiah_svm_pipeline.joblib`
- `models/svm_model/prediction_calibration.json`

Ekstraksi fitur dapat memerlukan waktu dan RAM besar karena setiap anotasi menghasilkan vektor 3.830 fitur. Jangan menutup proses sebelum selesai.

### 3. Jalankan desktop application
```powershell
python main.py
```
Pilih gambar, lalu tekan **Proses Identifikasi**. GUI menjalankan preprocessing, OpenCV segmentation, ROI, feature extraction, SVM, prediction validation, aggregation, dan visualization.

Catatan teknis:
- Anotasi YOLO hanya dipakai untuk membuat ROI berlabel saat training. Inference tetap memakai OpenCV klasik, bukan YOLO detector.
- Segmentasi OpenCV menghasilkan kandidat; objek yang tidak ditemukan oleh segmenter tidak dapat diklasifikasikan.
- Hasil `UNKNOWN` dikeluarkan dari total nominal.
- Jika artifact model/calibration belum ada atau tidak cocok, GUI menampilkan error dan tidak menghasilkan total.
- Kualitas deteksi/klasifikasi belum dinyatakan memenuhi target. Evaluasi test split dan evaluasi total nominal tetap menjadi Stage 15.


**Batasan feature dataset builder:** anotasi dataset menyediakan bounding box, bukan pixel-level mask. Karena itu, training membentuk mask ROI berbentuk persegi dari bounding box; inference menggunakan foreground mask dari segmentasi OpenCV. Perbedaan mask ini berpotensi menimbulkan domain gap pada fitur bentuk/tekstur dan wajib dievaluasi pada Stage 15. Jangan menganggap hasil training otomatis memenuhi target akurasi.
