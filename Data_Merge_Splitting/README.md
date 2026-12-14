# Kiểm tra dữ liệu nhận diện ngôn ngữ

Báo cáo ngày 14/12/2026. Thư mục này gồm mã tái tạo dữ liệu, hướng dẫn và báo cáo thống kê. Các bảng câu, cụm từ, nhãn token và danh sách khóa trùng được giữ ngoài thư mục công bố.

## Bắt đầu

Mở [hướng dẫn tải dữ liệu và chạy Python](DOWNLOAD.md), chọn nguồn phù hợp và chạy [build_dataset.py](build_dataset.py) với Python 3.12. Dùng `--mode mono` để tạo tập đơn ngữ, `--mode without-vietmix` để thêm hai cặp có nhãn token hoặc `--mode full` khi đã có quyền dùng VietMix.

| Mã | Công việc |
|---|---|
| [sources.py](sources.py) | Đọc nguồn gốc hoặc 10 CSV đã trích, lấy mẫu theo seed 42. |
| [monolingual.py](monolingual.py) | Cắt đoạn, tạo nhiễu và truy vết mẫu cùng nguồn. |
| [common.py](common.py) | Làm sạch, chuẩn hóa khóa, thống kê cân bằng và các khóa trùng. |
| [partition.py](partition.py) | Chia nguyên nhóm theo nhãn, độ dài và loại nhiễu. Kiểm tra rò rỉ sau khi đọc lại CSV. |
| [mixed.py](mixed.py) | Khôi phục nhãn token, tái tạo cụm Việt–Anh và kiểm tra độ phủ từng cặp. |

Bản kiểm thử dùng 10 CSV của nhóm và 1.002 trường văn bản Việt–Anh khôi phục từ bản ghép cục bộ. Sáu CSV đầu ra khớp từng byte với bản đã bàn giao. Chưa thử trực tiếp JSONL gốc từ tài khoản VietMix. Các tệp Tatoeba tải ở thời điểm khác có thể cho số liệu khác.

## Kết quả kiểm tra

- [Phân bố 5 ngôn ngữ](dataset_balance.csv) gồm 3.000 mẫu chuẩn mỗi ngôn ngữ và 3.971 mẫu nhiễu tiếng Việt. Tỷ lệ phần trăm được làm tròn đến hai chữ số thập phân.
- [Bảng kiểm tra](dataset_validation.xlsx) gồm ba trang **Phân bố**, **Chuyển ngữ** và **Đối soát**. Các tên CSV đầu vào trong báo cáo chỉ nguồn số liệu tại thời điểm kiểm tra.
- Trong 18.971 mẫu đơn ngữ, tập huấn luyện có 15.177 mẫu và tập kiểm thử có 3.794 mẫu. Khi chia, các dòng trùng khóa văn bản hoặc liên quan qua nhóm nguồn được giữ cùng tập. Hai tập không có khóa văn bản hay nhóm nguồn chung.
- Tập câu trộn có 1.425 mẫu Việt–Anh, 2.141 mẫu Tây Ban Nha–Anh và 2.337 mẫu Đức–Anh. Chưa có dữ liệu Pháp–Anh đã xác minh. Chỉ 4.478 mẫu LinCE và Denglisch có nhãn từng token. Nhãn cặp Việt–Anh dựa trên nguồn, từ vựng và kiểm tra một số mẫu bằng tay.

## Nguồn dữ liệu và phạm vi sử dụng

Nhóm đã chọn và cắt mẫu, chuẩn hóa văn bản, tạo biến thể tiếng Việt, gộp và chia lại dữ liệu. Các điều kiện dưới đây áp dụng riêng theo nguồn. Người cần văn bản để tái lập thí nghiệm nên tải trực tiếp từ nơi phát hành và tuân thủ điều kiện truy cập tương ứng.

| Nguồn | Phạm vi sử dụng và điều kiện cần lưu ý |
|---|---|
| [WiLI-2018, Martin Thoma](https://zenodo.org/records/841984) | Cơ sở dữ liệu dùng [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Khi công bố dữ liệu phái sinh thuộc phạm vi giấy phép, cần giữ thông báo, áp dụng điều kiện chia sẻ tương ứng và cung cấp dữ liệu hoặc cách tái tạo theo mục 4.6. Văn bản Wikipedia có [điều kiện ghi công và cấp phép riêng](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use). |
| [Tatoeba](https://tatoeba.org/en/downloads) | Câu văn do cộng đồng [Tatoeba](https://tatoeba.org) đóng góp, theo [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/deed.en). Khi chia sẻ bản đã sửa, ghi công, nêu thay đổi và giữ liên kết nguồn cùng thông tin tác giả được cung cấp. Xem [hướng dẫn ghi công](https://en.wiki.tatoeba.org/articles/show/faq). |
| [ViLexNorm](https://github.com/ngxtnhi/ViLexNorm) | Nguồn của 1.000 mẫu teencode. [Nguyen, Le và Nguyen, 2024](https://aclanthology.org/2024.eacl-long.85/). Kho tác giả công bố [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Cần ghi công, nêu thay đổi, dùng phi thương mại và chia sẻ bản chuyển thể theo cùng điều kiện. |
| [VietMix](https://huggingface.co/datasets/razent/vietmix) | Chỉ dùng cho nghiên cứu phi thương mại. Nguồn cấm phân phối lại hoặc lưu trữ lại để chia sẻ. Mỗi người tự yêu cầu quyền truy cập từ nguồn. |
| [LinCE](https://aclanthology.org/2020.lrec-1.223/) qua [CodeMixBench](https://huggingface.co/datasets/CodeMixBench/CodeMixBench) | Bản tổng hợp ghi Apache 2.0. Chưa xác nhận quyền phân phối lại nguyên văn bài Twitter của tập tiếng Tây Ban Nha–Anh. [Chính sách của X](https://docs.x.com/developer-terms/policy) có giới hạn và ngoại lệ riêng theo cách truy cập. |
| [Denglisch](https://github.com/HaifaCLG/Denglisch) | [Bài báo](https://aclanthology.org/2023.sigtyp-1.5/) mô tả dữ liệu Reddit. Chưa tìm thấy giấy phép rõ ràng cho phép phát hành lại văn bản trong kho tác giả. |

Các phép so trùng dựa trên chuẩn Unicode NFC, gộp khoảng trắng và bỏ phân biệt chữ hoa, chữ thường. Chúng không phát hiện mọi câu diễn đạt lại. Đây là kết quả trên phép chia riêng của dự án, không dùng để so trực tiếp với điểm trên tập kiểm thử WiLI chính thức.
