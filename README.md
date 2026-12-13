[README_hasil.md](https://github.com/user-attachments/files/36284888/README_hasil.md)
## Perbandingan Model (5-fold CV, metrik: F1-macro)

| Model               |   CV Accuracy |   CV F1-macro |
|:--------------------|--------------:|--------------:|
| Logistic Regression |        0.7908 |        0.7914 |
| Gradient Boosting   |        0.7683 |        0.7695 |
| Random Forest       |        0.7542 |        0.7551 |

Model terpilih: **Logistic Regression**.

## Keseimbangan Kelas

| complexity_class   |   count |
|:-------------------|--------:|
| Rendah             |     500 |
| Tinggi             |     500 |
| Sedang             |     500 |

Rasio min/max = 1.00. Dianggap cukup seimbang, tanpa penanganan khusus.

## Hyperparameter Tuning

F1-macro CV: 0.7914 -> 0.8133. Parameter: `{'m__C': 100}`

## Hasil Data Uji

Accuracy 0.7933, F1-macro 0.7933

```
              precision    recall  f1-score   support

      Rendah      0.843     0.860     0.851       100
      Sedang      0.690     0.690     0.690       100
      Tinggi      0.847     0.830     0.838       100

    accuracy                          0.793       300
   macro avg      0.793     0.793     0.793       300
weighted avg      0.793     0.793     0.793       300

```

## Anti-leakage

Kolom tidak dipakai sebagai fitur: production_hours_total, delivery_days_actual, is_late, order_id, row_id, order_date
