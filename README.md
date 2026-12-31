# NLP Language Detection — Nhận diện Ngôn ngữ Văn bản Đa lớp (6 Nhãn)

Hệ thống nhận diện ngôn ngữ ở cấp độ câu và cụm từ ngắn với **6 nhãn đầu ra**, giải quyết đồng thời văn bản đơn ngữ chuẩn và văn bản tiếng Việt không chuẩn (không dấu, viết tắt/teencode, lỗi gõ phím Telex, và câu pha trộn tiếng Anh). Toàn bộ mô hình nhúng từ (**FastText**) và mạng phân loại (**Bi-LSTM**) được tự xây dựng và huấn luyện từ đầu, không sử dụng mô hình *pre-trained* và không dùng AI sinh dữ liệu.

---

## 1. Bài toán & Nhãn đầu ra

Hệ thống tiếp nhận chuỗi văn bản thuộc **3 cấp độ độ dài** (`very_short`: 2–3 từ, `short`: 4–6 từ, `full`: từ 7 từ trở lên) và phân loại vào **1 trong 6 nhãn**:

| Nhãn | Mô tả | Nguồn dữ liệu gốc |
| :--- | :--- | :--- |
| `vi` | Tiếng Việt chuẩn | WiLI, Tatoeba |
| `en` | Tiếng Anh chuẩn | WiLI, Tatoeba |
| `fr` | Tiếng Pháp chuẩn | WiLI, Tatoeba |
| `es` | Tiếng Tây Ban Nha chuẩn | WiLI, Tatoeba |
| `de` | Tiếng Đức chuẩn | WiLI, Tatoeba |
| `vi_nonstandard` | Tiếng Việt không chuẩn & pha trộn (không dấu, teencode, typo Telex, `vi-en` code-switching) | ViLexNorm, VietMix, tự sinh lỗi Telex / lược dấu từ câu Việt chuẩn |

* **Tiền xử lý (`src/preprocess.py`):** Giải mã HTML entity, loại bỏ thẻ HTML, URL, emoji và emoticon ASCII; chuẩn hóa chữ thường và khoảng trắng; giữ nguyên stop words, dấu câu, dấu thanh và các biến thể teencode/typo để bảo toàn tín hiệu nhận diện.
* **Chia tập dữ liệu (`src/partition.py`):** Chia tỷ lệ **80% `train.csv` (14.278 mẫu) – 20% `test.csv` (3.569 mẫu)** có phân tầng theo nhãn và độ dài, gom nhóm theo `split_group_id` để đảm bảo không rò rỉ dữ liệu giữa tập huấn luyện và tập kiểm thử.

---

## 2. Kiến trúc Hệ thống

1. **Word Embedding tự xây dựng (`models/custom_fasttext.model`):**
   * Huấn luyện từ đầu bằng thuật toán **FastText (Skip-gram)** chỉ trên tập `train.csv` (`vector_size=100`, n-gram ký tự `min_n=2, max_n=5`).
   * Giúp sinh vector ổn định cho cả từ chuẩn lẫn từ ngoài từ điển (teencode, viết tắt, lỗi gõ phím, từ chêm tiếng Anh).
2. **Mô hình phân loại chuỗi (`Bi-LSTM`):**
   * Chuỗi vector từ → **Bi-LSTM 2 lớp** đọc ngữ cảnh hai chiều trái–phải → **Masked Mean Pooling** → Lớp tuyến tính + Softmax → Xác suất **6 nhãn**.

---

## 3. Kết quả Thực nghiệm

### Tổng quan (Train vs. Test)

| Tập dữ liệu | Số mẫu | Accuracy | Macro Precision | Macro Recall | Macro F1-score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 14.278 | 95,86% | 0,9588 | 0,9587 | 0,9586 |
| **Test** | 3.569 | 94,56% | 0,9456 | 0,9457 | 0,9456 |

### Hiệu năng chi tiết trên tập Test theo từng nhãn & độ dài

| Nhãn | Precision | Recall | F1-score | Số mẫu | | Cấp độ độ dài | Số mẫu | Accuracy | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | --- | :--- | :---: | :---: | :---: |
| `en` | 0,9866 | 0,9916 | 0,9891 | 595 | | `very_short` (2–3 từ) | 1.128 | 94,06% | 0,9375 |
| `de` | 0,9966 | 0,9816 | 0,9890 | 598 | | `short` (4–6 từ) | 1.187 | 94,19% | 0,9402 |
| `es` | 0,9784 | 0,9882 | 0,9833 | 595 | | `full` (7+ từ) | 1.254 | 95,37% | 0,9565 |
| `fr` | 0,9815 | 0,9848 | 0,9831 | 591 | | | | | |
| `vi` | 0,8602 | 0,8748 | 0,8674 | 591 | | | | | |
| `vi_nonstandard` | 0,8705 | 0,8531 | 0,8617 | 599 | | | | | |

* **Độ chính xác theo phân nhóm nguồn/nhiễu trên `test.csv`:** `no_accent` **97,21%**, `monolingual` **96,43%**, `codeswitch` **92,78%**, `teencode` **88,33%**, `typo` **53,33%**.

### Ma trận nhầm lẫn 6×6 (Confusion Matrix)

![Confusion Matrix Normalized](results/confusion_matrix_normalized.png)

---

## 4. Hướng dẫn Cài đặt & Chạy Hệ thống

### Bước 1: Cài đặt thư viện
```bash
pip install -r requirements.txt
# Hoặc nếu dùng uv:
uv pip install -r requirements.txt
```

### Bước 2: Tái tạo trọng số FastText (Bắt buộc)
Do file trọng số n-gram của FastText (`models/custom_fasttext.model.wv.vectors_ngrams.npy`, ~763 MB) vượt quá giới hạn dung lượng của GitHub nên không được đẩy lên repository. Chạy lệnh sau để huấn luyện lại vào đúng thư mục `models/` (mất vài giây):
```bash
python src/train_embedding.py
```

### Bước 3: Đánh giá hoặc huấn luyện lại Bi-LSTM (Tùy chọn)
Repository đã kèm sẵn trọng số tốt nhất tại `models/bilstm_best.pt`. Có thể chạy lại bước đánh giá trên `train.csv` và `test.csv` (xuất số liệu & ma trận nhầm lẫn vào `results/`):
```bash
python src/evaluate_bilstm.py
```
*(Nếu muốn huấn luyện lại Bi-LSTM từ đầu, chạy `python src/train_bilstm.py` trước khi chạy `evaluate_bilstm.py`.)*

### Bước 4: Khởi chạy Demo (Streamlit)
```bash
streamlit run src/demo.py
# Hoặc:
uv run streamlit run src/demo.py
```

---

## 5. Cấu trúc Thư mục

```text
NLP-Language-Detection/
├── .gitignore
├── README.md
├── requirements.txt
├── dataset/
│   ├── prepared/
│   │   ├── code_switching/
│   │   │   └── vietmix_test_set.jsonl
│   │   ├── tatoeba/
│   │   │   ├── de.csv
│   │   │   ├── en.csv
│   │   │   ├── es.csv
│   │   │   ├── fr.csv
│   │   │   └── vi.csv
│   │   ├── wili/
│   │   │   ├── de.csv
│   │   │   ├── en.csv
│   │   │   ├── es.csv
│   │   │   ├── fr.csv
│   │   │   └── vi.csv
│   │   └── vilexnorm.csv
│   └── processed/
│       ├── balance.csv
│       ├── codeswitching.csv
│       ├── codeswitching_cleaned.csv
│       ├── duplicates.csv
│       ├── full_dataset_cleaned.csv
│       ├── monolingual_multilength.csv
│       ├── monolingual_multilength_cleaned.csv
│       ├── monolingual_multilength_with_origin.csv
│       ├── noisy_vi.csv
│       ├── noisy_vi_cleaned.csv
│       ├── noisy_vi_with_origin.csv
│       ├── segmented_dataset.csv                     # File trung gian (tạo bởi text_segmentation.py, không đẩy lên Git)
│       ├── test.csv
│       └── train.csv
├── models/
│   ├── bilstm_best.pt
│   ├── bilstm_config.json
│   ├── bilstm_training_log.csv
│   ├── custom_fasttext.model                         # Tự tạo khi chạy train_embedding.py (không đẩy lên Git) / Hoặc tải từ Drive (đã đẩy lên thư mục models/)
│   ├── custom_fasttext.model.wv.vectors_ngrams.npy   # Tự tạo khi chạy train_embedding.py (~763 MB, vượt giới hạn GitHub) / Hoặc tải từ Drive (đã đẩy lên thư mục models/)
│   └── embedding_similarity_log.txt
├── results/
│   ├── confusion_matrix_counts.png
│   ├── confusion_matrix_normalized.png
│   ├── misclassified_samples.csv
│   ├── overall_metrics.csv
│   ├── per_label_metrics.csv
│   ├── per_length_metrics.csv
│   └── per_subgroup_metrics.csv
└── src/
    ├── build_dataset.py
    ├── common.py
    ├── data_loading.py
    ├── demo.py
    ├── evaluate_bilstm.py
    ├── export_monolingual_multilength.py
    ├── generate_noisy_data.py
    ├── mixed.py
    ├── monolingual.py
    ├── partition.py
    ├── preprocess.py
    ├── process_codeswitching.py
    ├── run_preprocessing.py
    ├── test_dataset.py
    ├── test_preprocess.py
    ├── text_segmentation.py
    ├── train_bilstm.py
    └── train_embedding.py
```

---

## 6. Nhóm thực hiện

* **Thành viên:** Phạm Thanh Hồng Hạnh, Phạm Thị Thuý Hằng, Lê Thị Anh Thư, Trương Nguyễn Thảo Uyên.
