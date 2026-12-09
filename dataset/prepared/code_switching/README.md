# Dữ liệu chuyển ngôn ngữ cho mục 6

Hai bộ đều lấy văn bản trộn tự nhiên từ mạng xã hội và có nhãn ngôn ngữ ở cấp token do con người gán. Bảng Excel và JSONL đã chuẩn bị nằm trong thư mục dataset cục bộ. Bảng Excel ghi số mẫu, số token theo nhãn, độ dài, ký tự bất thường và mẫu trùng.

| Cặp ngôn ngữ | Nguồn | Dữ liệu đã chuẩn bị | Số mẫu | Có cả hai nhãn ngôn ngữ |
|---|---|---|---:|---:|
| Anh–Tây Ban Nha | LinCE LID `lid_spaeng`, tập `dev` qua CodeMixBench | `lince_es_en_dev.jsonl` | 3.332 | 1.142 |
| Anh–Đức | Denglisch, tập gán tay trên Reddit | `denglisch_de_en_manual.jsonl` | 4.202 | 1.299 |

## Nguồn và điều kiện sử dụng

- LinCE dùng dữ liệu Twitter từ CALCS 2016. Tệp `lid_spaeng.csv` là bản phát hành lại của CodeMixBench, đủ 3.332 mẫu `dev`. Kết nối tới máy chủ LinCE gốc hết thời gian chờ. Tập `train` và tập `test` chính thức chưa có trong thư mục. Giấy phép của phần văn bản Twitter gốc chưa được xác minh. [Bài báo LinCE](https://aclanthology.org/2020.lrec-1.223/) · [Cách gán nhãn CALCS 2016](https://aclanthology.org/W16-5805/) · [Bản CSV đã tải](https://huggingface.co/datasets/CodeMixBench/CodeMixBench/blob/b1b6974fd8a5c614d28944021449f5bfad43b70c/lid/lid_spaeng.csv).
- Denglisch dùng tệp gán tay `Manu_corpus.csv.zip`. Bản nguồn gồm 82.668 dòng dữ liệu, 4.205 nhóm câu theo khóa nguồn và 962 bình luận theo cặp `(source, sen_id)`. Sau khi xử lý dấu ngắt và ô token rỗng, còn 4.202 câu. Kho tác giả không nêu giấy phép riêng cho corpus. [Bài báo Denglisch](https://aclanthology.org/2023.sigtyp-1.5/) · [Bản ZIP đã tải](https://github.com/HaifaCLG/Denglisch/blob/091013054fc4c5d40ede8c9692df572459a70832/corpus/Manu_corpus.csv.zip).
- Có nghiên cứu về Anh–Pháp trên Twitter. Chưa xác minh được bản tải có nhãn ngôn ngữ từng token tương ứng với văn bản để chấm hệ thống. [Nghiên cứu Anh–Pháp](https://scholarworks.iu.edu/journals/index.php/li/article/view/37461).

## Đọc tệp JSONL

Mỗi dòng là một mẫu. `tokens[i]`, `labels[i]` và `source_labels[i]` cùng chỉ đến token ở vị trí `i`. `labels` dùng mã `en`, `es`, `de` và giữ nhãn bổ sung như `mixed`, `other`, `shared_en`. `source_labels` giữ nhãn chi tiết của tác giả. `has_both_languages` có giá trị `true` nếu có ít nhất một token mang mỗi nhãn ngôn ngữ trong cặp.

LinCE giữ chỉ số `index` làm `sample_id`. Denglisch dùng khóa `source/sen_id/sen_num` làm `sample_id` và để `source_split` là `null` vì tệp gán tay chưa chia tập. Khi gom Denglisch theo khóa câu, bỏ dòng đánh dấu hết câu, bỏ dấu ngắt đoạn, bỏ ba dòng token rỗng và ba nhóm câu rỗng tương ứng. Một dấu ngắt đoạn có chữ dính kèm được giữ phần chữ với nhãn `unknown`.

## Hướng dẫn sử dụng

1. Có thể giữ cả hai bộ làm tập đánh giá độc lập nếu quá trình huấn luyện và chọn tham số chưa dùng đến chúng. Nếu chia Denglisch thành nhiều tập, gom theo bình luận `(source, sen_id)` để các câu từ cùng bình luận nằm cùng tập.
2. Rà trùng theo NFC và không phân biệt hoa/thường trước khi chấm. Bảng ghi 8 nhóm trùng trong LinCE và 21 nhóm trong Denglisch. Đối chiếu tiếp với dữ liệu dùng để huấn luyện.
3. Giữ thứ tự và ngữ cảnh token khi chạy HMM. Khi chấm F1 theo ngôn ngữ, lấy các vị trí có nhãn `en/es/de` phù hợp với từng cặp. Báo cáo thêm điểm trên các mẫu có `has_both_languages = true`. Giữ đầy đủ dấu câu và các nhãn đặc biệt trong dữ liệu để nhóm có thể đánh giá riêng.
4. Hai bộ được lưu để khảo sát cục bộ. Chỉ chia sẻ lại văn bản gốc lên GitHub sau khi xác nhận điều kiện phân phối dữ liệu của nguồn.
