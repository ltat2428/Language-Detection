# Language-Detection
## Cấu trúc thư mục dự án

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
