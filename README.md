# Language-Detection
## Cấu trúc thư mục dự án

```text
NLP-Language-Detection/
├── dataset/
│   ├── prepared/                   # Dữ liệu thô đầu vào
│   │   ├── wili/                   # en.csv, de.csv, es.csv, fr.csv, vi.csv
│   │   ├── tatoeba/                # en.csv, de.csv, es.csv, fr.csv, vi.csv
│   │   ├── code_switching/         # Manu_corpus.csv, lid_spaeng.csv, vietmix_test_set.jsonl
│   │   ├── vilexnorm.csv           # Dữ liệu teencode/viết tắt tiếng Việt
│   │   └── ...
│   └── processed/                  # Dữ liệu đầu ra sau xử lý
│       ├── monolingual_multilength.csv
│       ├── monolingual_multilength_with_origin.csv
│       ├── noisy_vi.csv
│       ├── noisy_vi_with_origin.csv
│       ├── codeswitching.csv
│       └── ...
├── models/                                      # Mô hình Embedding & phân loại đã huấn luyện
│   ├── custom_fasttext.model
│   ├── embedding_similarity_log.txt
│   └── ...
├── src/                            # Mã nguồn xử lý dữ liệu & tiền xử lý
│   ├── data_loading.py
│   ├── text_segmentation.py
│   ├── export_monolingual_multilength.py
│   ├── generate_noisy_data.py
│   ├── process_codeswitching.ipynb
│   ├── preprocess.py
│   └── ...
└── README.md
