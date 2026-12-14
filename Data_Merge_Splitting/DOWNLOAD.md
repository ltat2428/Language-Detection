# Tải nguồn và tái tạo bộ dữ liệu

Mã chạy trên máy cá nhân, không đăng nhập hay tự tải dữ liệu. Chọn chế độ trước khi tải. Chỉ lấy các nguồn mà bạn có quyền sử dụng. Xem [điều kiện từng nguồn](README.md).

| Chế độ | Cần tải | Kết quả với bản nguồn của nhóm |
|---|---|---|
| `mono` | WiLI, Tatoeba, ViLexNorm | 5 CSV gồm 15.177 mẫu train và 3.794 mẫu test cùng ba bảng gộp, cân bằng và rà trùng |
| `without-vietmix` | Như trên, thêm Denglisch và LinCE | 6 CSV, có 4.478 mẫu trộn Đức–Anh và Tây Ban Nha–Anh |
| `full` | Tất cả nguồn, gồm VietMix có quyền truy cập | 6 CSV, có 5.903 mẫu trộn gồm cả Việt–Anh |

## 1. Cài môi trường

Dùng Python 3.12. Mở PowerShell tại thư mục chứa [build_dataset.py](build_dataset.py). Các lệnh dưới đây không yêu cầu kích hoạt môi trường.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Trên Linux hoặc macOS, dùng `python3.12 -m venv .venv` rồi thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python` trong các lệnh tiếp theo.

## 2. Đặt tệp đúng vị trí

Nếu đã có thư mục `dataset` của nhóm chứa 10 CSV đã trích, xem ngay mục 3. Nếu bắt đầu từ nguồn, tạo cây thư mục sau ngay cạnh mã. Giữ nguyên các tệp nén.

```text
private_data/
├── prepared/
│   └── vilexnorm/train.csv
└── raw/
    ├── wili/wili-2018.zip
    ├── tatoeba/
    │   ├── eng_sentences_detailed.tsv.bz2
    │   ├── deu_sentences_detailed.tsv.bz2
    │   ├── spa_sentences_detailed.tsv.bz2
    │   ├── fra_sentences_detailed.tsv.bz2
    │   └── vie_sentences_detailed.tsv.bz2
    └── code_switching/
        ├── Manu_corpus.csv.zip
        ├── lid_spaeng.csv
        └── vietmix_test_set.jsonl
```

1. **WiLI-2018.** Mở [Zenodo](https://zenodo.org/records/841984), tải [wili-2018.zip](https://zenodo.org/records/841984/files/wili-2018.zip?download=1). Mã đọc cả hai phần gốc và giữ ID dòng nguồn.
2. **Tatoeba.** Từ [trang xuất dữ liệu](https://tatoeba.org/en/downloads), tải bản có thông tin chi tiết cho [Anh](https://downloads.tatoeba.org/exports/per_language/eng/eng_sentences_detailed.tsv.bz2), [Đức](https://downloads.tatoeba.org/exports/per_language/deu/deu_sentences_detailed.tsv.bz2), [Tây Ban Nha](https://downloads.tatoeba.org/exports/per_language/spa/spa_sentences_detailed.tsv.bz2), [Pháp](https://downloads.tatoeba.org/exports/per_language/fra/fra_sentences_detailed.tsv.bz2) và [Việt](https://downloads.tatoeba.org/exports/per_language/vie/vie_sentences_detailed.tsv.bz2). Bản tải thay đổi theo thời gian. Để khớp khảo sát ban đầu, mã đọc lần lượt 192.079, 92.341 và 178.051 dòng đầu của tiếng Anh, Đức và Pháp. Hai bản còn lại dùng toàn bộ. Mỗi ngôn ngữ lấy 10.000 câu sau lọc với seed 42.
3. **ViLexNorm.** Tải [data/train.csv của tác giả](https://github.com/ngxtnhi/ViLexNorm/blob/main/data/train.csv) bằng nút tải tệp gốc. Đặt tại `prepared/vilexnorm/train.csv`. Giữ cột chỉ mục đầu tiên cùng `original` và `normalized`. Mã cũng đọc được cột chỉ mục đã đổi tên thành `source_row`.
4. **Denglisch.** Tải [Manu_corpus.csv.zip từ kho tác giả](https://github.com/HaifaCLG/Denglisch/blob/091013054fc4c5d40ede8c9692df572459a70832/corpus/Manu_corpus.csv.zip). Chọn bản gán nhãn thủ công.
5. **LinCE.** [Trang dự án gốc](https://ritual.uh.edu/lince/) và [bài báo](https://aclanthology.org/2020.lrec-1.223/) mô tả bộ dữ liệu. Để tái tạo đúng, nhóm đã dùng [bản lid_spaeng.csv của CodeMixBench](https://huggingface.co/datasets/CodeMixBench/CodeMixBench/blob/b1b6974fd8a5c614d28944021449f5bfad43b70c/lid/lid_spaeng.csv). Đây là bản phát hành lại của tập dev. Giữ các cột `index`, `tokens` và `answer`.
6. **VietMix.** Đăng nhập [trang của tác giả](https://huggingface.co/datasets/razent/vietmix), đọc điều kiện và yêu cầu quyền truy cập bằng tài khoản cá nhân. Sau khi được cấp quyền, mở Files và tải `vietmix_test_set.jsonl`. Giữ thứ tự 1.002 bản ghi và cột `vi`. Chương trình không cần bản dịch `en`. Khi chưa có quyền, chọn `without-vietmix`.

## 3. Chạy chương trình

**Đã có 10 CSV của nhóm.** Nếu thư mục mã nằm ngay trong `dataset`, chạy lệnh sau. Dấu `..` chỉ thư mục cha chứa `prepared` và `raw`.

```powershell
.\.venv\Scripts\python.exe build_dataset.py --data .. --prepared --mode without-vietmix --out local_results_no_vi_mix --check-reference
```

Tùy chọn `--prepared` thay thế riêng bước đọc WiLI và Tatoeba. Cả `prepared/wili` lẫn `prepared/tatoeba` phải chứa `en.csv`, `de.csv`, `es.csv`, `fr.csv`, `vi.csv` có các cột `source_id`, `text`, `label`. Vẫn cần ViLexNorm và các nguồn trộn tương ứng. Nếu có VietMix, đặt đúng tệp ở `../raw/code_switching/`, đổi chế độ thành `full` và chọn tên thư mục đầu ra mới.

**Tải mới theo mục 2.** Chọn một lệnh dưới đây theo nguồn đang có.

```powershell
.\.venv\Scripts\python.exe build_dataset.py --mode mono --out local_results_mono
.\.venv\Scripts\python.exe build_dataset.py --mode without-vietmix --out local_results_no_vi_mix
.\.venv\Scripts\python.exe build_dataset.py --mode full --out local_results_full
```

## 4. Đọc kết quả và xử lý sai khác

- Chương trình kiểm tra các tệp sau khi ghi, rồi mới đưa vào thư mục đích. Khi chạy lại, chọn tên thư mục mới để giữ kết quả cũ.
- `full_dataset_cleaned.csv`, `dataset_balance.csv` và `duplicate_review.csv` dùng để đối chiếu. Chỉ sử dụng `text` của `train.csv` làm đầu vào huấn luyện. Giữ `test.csv` và `test_codeswitching.csv` để đánh giá riêng.
- Kết quả `6/6` hoặc `5/5` nghĩa là SHA-256 khớp bản đối chiếu của chế độ tương ứng trong [reference.json](reference.json). Nếu bản nguồn thay đổi, chương trình liệt kê tệp lệch. Thêm `--check-reference` để dừng trước khi xuất khi có sai khác. Excel là báo cáo đã chốt, không tự cập nhật theo lần chạy mới.
- [selection.json](selection.json) lưu vị trí cắt cụm, số thứ tự mẫu đã loại và mã kiểm tra toàn tập. Các vị trí cố định tái hiện bước đã rà, không dùng để gán nhãn cho dữ liệu mới. Khi phát hiện khác thứ tự hoặc nội dung nguồn trộn, chương trình luôn dừng. Hãy đối chiếu phiên bản nguồn trước khi chạy lại.
- Mã kiểm tra trùng theo khóa Unicode, ID nguồn và nhóm liên quan, giữ tiếng Việt nhiễu ở nhãn `vi`. Các cột `tokens`, `token_labels` và `source_labels` là mảng JSON ở LinCE và Denglisch. Ba cột này để trống ở VietMix.
- Bản tái tạo có thể chứa số liên hệ, email hoặc tài khoản mạng xã hội giống dữ liệu nguồn. Chỉ giữ cục bộ. Không tải lên GitHub các tệp nguồn, CSV câu, tệp rà trùng hoặc thư mục kết quả. `.gitignore` không loại được tệp Git đã theo dõi từ trước.
