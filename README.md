# Aneka Furniture AI Service (Tim A26-CS022)

Layanan kecerdasan buatan berbasis REST API (FastAPI) yang di-deploy di Vercel (`https://aneka-furniture-ai.vercel.app`) untuk mendukung Sistem Informasi Manajemen Pesanan dan Monitoring Pengiriman Toko Aneka Furniture.

## Permasalahan yang Diselesaikan
1. **Generative AI (`POST /api/extract-order`):** Sebelumnya admin harus membaca chat pesanan pelanggan di WhatsApp dan mengetik ulang spesifikasinya secara manual. Fitur ini mengekstrak teks mentah pesanan menjadi data terstruktur untuk mengisi form pesanan secara otomatis.
2. **Machine Learning (`POST /api/predict-complexity`):** Tim produksi kesulitan memperkirakan tingkat kesulitan pesanan yang masuk. Model klasifikasi ini memprediksi kategori kompleksitas pesanan (**Rendah**, **Sedang**, atau **Tinggi**) beserta probabilitasnya sebagai acuan perencanaan jadwal produksi.

## Sumber Dataset, Library, & API
* **Dataset:** `order_complexity_cleaned.csv` (1.500 baris, 21 kolom; dataset sintetis yang disiapkan oleh tim Data Science A26-CS022).
* **API Generative AI:** Google Gemini (`gemini-3.5-flash-lite`) melalui `google-genai` SDK.
* **Library & Framework:** Python, FastAPI, Uvicorn, Pydantic, Scikit-learn (`1.10.0`), Pandas, Joblib, Python-dotenv.
* **Deployment:** Vercel (`https://aneka-furniture-ai.vercel.app/docs`).

## Perbandingan Model (5-fold CV, metrik: F1-macro)

| Model | CV Accuracy | CV F1-macro |
| :--- | ---: | ---: |
| Logistic Regression | 0.7908 | 0.7914 |
| Gradient Boosting | 0.7683 | 0.7695 |
| Random Forest | 0.7542 | 0.7551 |

**Model terpilih: Logistic Regression.**  
**Alasan pemilihan:** Logistic Regression menghasilkan skor tertinggi pada *5-fold cross-validation* (F1-macro `0.7914`, akurasi `0.7908`), mengungguli Gradient Boosting dan Random Forest. Hubungan antarfitur pada dataset ini cukup sederhana sehingga model linear lebih stabil dan tidak mudah *overfit* pada 1.200 baris data latih.

## Keseimbangan Kelas

| complexity_class | count |
| :--- | ---: |
| Rendah | 500 |
| Tinggi | 500 |
| Sedang | 500 |

Rasio min/max = 1.00. Dianggap cukup seimbang, tanpa penanganan khusus.

## Hyperparameter Tuning

F1-macro CV: `0.7914` -> `0.8133`. Parameter: `{'m__C': 100}`

## Hasil Data Uji

Accuracy `0.7933`, F1-macro `0.7933` (300 baris data uji terpisah).

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Rendah | 0.843 | 0.860 | 0.851 | 100 |
| Sedang | 0.690 | 0.690 | 0.690 | 100 |
| Tinggi | 0.847 | 0.830 | 0.838 | 100 |
| **Accuracy** | - | - | **0.793** | **300** |
| **Macro Avg** | **0.793** | **0.793** | **0.793** | **300** |
| **Weighted Avg** | **0.793** | **0.793** | **0.793** | **300** |

## Anti-leakage

Kolom tidak dipakai sebagai fitur: `production_hours_total`, `delivery_days_actual`, `is_late`, `order_id`, `row_id`, `order_date`.
