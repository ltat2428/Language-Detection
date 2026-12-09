# Khảo sát dữ liệu 5 ngôn ngữ

Đơn ngữ gồm tiếng Việt (`vi`), Anh (`en`), Đức (`de`), Pháp (`fr`) và Tây Ban Nha (`es`). [Bảng thống kê Excel](Bang_thong_ke_khao_sat_5_ngon_ngu.xlsx) có số lượng mẫu, phân bố độ dài, các cờ chất lượng và kết quả khảo sát VietMix.

## Dữ liệu đơn ngữ

| Ngôn ngữ | WiLI-2018 | Tatoeba | Tổng bản ghi |
|---|---:|---:|---:|
| Việt `vi` | [1.000 đoạn](prepared/wili/vi.csv) | [10.000 câu](prepared/tatoeba/vi.csv) | 11.000 |
| Anh `en` | [1.000 đoạn](prepared/wili/en.csv) | [10.000 câu](prepared/tatoeba/en.csv) | 11.000 |
| Đức `de` | [1.000 đoạn](prepared/wili/de.csv) | [10.000 câu](prepared/tatoeba/de.csv) | 11.000 |
| Pháp `fr` | [1.000 đoạn](prepared/wili/fr.csv) | [10.000 câu](prepared/tatoeba/fr.csv) | 11.000 |
| Tây Ban Nha `es` | [1.000 đoạn](prepared/wili/es.csv) | [10.000 câu](prepared/tatoeba/es.csv) | 11.000 |
| **Tổng** | **5.000 đoạn** | **50.000 câu** | **55.000** |

- **WiLI** giữ 500 đoạn `train` và 500 đoạn `test` cho mỗi tiếng. Văn bản là đoạn Wikipedia và có thể chứa nhiều câu. Độ dài trung bình theo tiếng dao động 59,50–78,03 đơn vị. Cột `source_record` cho biết vị trí trong split gốc. [Bản phát hành WiLI](https://zenodo.org/records/841984)
- **Tatoeba** có `source_split=unsplit` và độ dài trung bình 7,30–8,63 đơn vị theo tiếng. Mẫu Việt và Tây Ban Nha lấy từ các gói đã tải đầy đủ. Mẫu Anh, Đức và Pháp lấy từ phần đầu tải được. Cách lọc trước lấy mẫu `es` có thêm cờ câu cụt và khử trùng. [Nguồn Tatoeba](https://tatoeba.org/en/downloads)
- Hai nguồn dùng chung các cột `source_id`, `text`, `label`, `source_language`, `source_split`, `source_record`, `owner`, `date_added`, `date_modified`, `source_url`. `label` là nhãn ngôn ngữ ở cấp bản ghi. Dùng ID và cột nguồn để truy vết, giữ `owner` và `source_url` khi dùng các câu Tatoeba. [Thông tin nguồn và ghi công](DATA_SOURCES.md)

## Kết quả rà chất lượng

- Cả 55.000 bản ghi khảo sát đều có văn bản và nhãn nguồn. WiLI Pháp có 8 lượt trùng dư trong file và WiLI Tây Ban Nha có 4 lượt. Tatoeba Pháp có 1 lượt trùng dư. Các số này đếm bản sao sau bản đầu theo NFC và khoảng trắng đã gộp.
- WiLI Tây Ban Nha có một nhóm trùng qua hai tập gồm `wili:train:43288`, `wili:train:48026`, `wili:train:87387`, `wili:test:3861` và `wili:test:49564`. Có 272 đoạn chứa U+200B và 168 đoạn trên 100 đơn vị. WiLI Pháp cũng có 2 nhóm trùng qua `train` và `test` cần rà. Bộ lọc ở bước sau cần xử lý các nhóm này trước khi cắt.
- Tatoeba Tây Ban Nha có **444.181** dòng gốc, **3.922** dòng bị loại và **440.259** câu qua lọc. Sau đó lấy **10.000** câu ngẫu nhiên không hoàn lại với seed 42. Mẫu có 1.118 câu dài 2–3 đơn vị, 4.244 câu dài 4–6 đơn vị và 4.638 câu từ 7 đơn vị. Hai câu trên 100 đơn vị được gắn cờ. Bộ lọc câu cụt dựa trên dấu hiệu hình thức và có rà mẫu, nên vẫn có thể sót lỗi chính tả hoặc ngữ pháp.

## VietMix

Đã khảo sát **1.002 cặp** trong tập `test` qua bản xem chính thức. Mỗi dòng có hai trường chuỗi `vi` và `en`. `vi` chứa văn bản pha Việt–Anh và `en` là bản dịch Anh. Tệp phát hành không có nhãn ngôn ngữ từng token. Số liệu VietMix được ghi ở tab riêng trong bảng Excel. Tệp gốc tải qua tài khoản được cấp quyền theo điều khoản nghiên cứu của nguồn. [Trang truy cập VietMix](https://huggingface.co/datasets/razent/vietmix)

## Quy chuẩn cắt ngắn

1. Đếm mỗi mảnh cách nhau bằng khoảng trắng có ít nhất một chữ hoặc số là một đơn vị. Chuẩn hóa NFC và giữ nguyên dấu.
2. Tách đoạn WiLI thành câu rồi cắt cụm 2–3 hoặc 4–6 đơn vị liền nhau trong một câu. Mức `full` giữ cả câu từ 7 đơn vị. Dùng ngưỡng trên 100 để gắn cờ rà soát.
3. Giữ split gốc của WiLI. Gom bản trùng và liên kết bản dịch của Tatoeba trước khi chia. Mọi mẫu cắt từ cùng một bản ghi kế thừa cùng split. So trùng lại sau cắt rồi cân bằng theo ngôn ngữ, split và mức độ dài.

## Quyết định về Leipzig News 2024 và Universal Dependencies

**Dùng WiLI và Tatoeba làm hai nguồn đơn ngữ chính.** Đã đếm lại 10 CSV khảo sát. Mỗi tiếng có 500 đoạn WiLI train, 500 đoạn WiLI test và 10.000 câu Tatoeba chưa chia tập. Cân bằng lại theo ngôn ngữ, split và mức độ dài sau lọc và cắt.

| Nguồn bổ sung đang có | Kết quả rà | Cách dùng |
|---|---|---|
| Leipzig News 2024 30K | Bốn gói Anh, Đức, Pháp, Tây Ban Nha có 30.000 câu mỗi tiếng. Danh mục Leipzig có News tiếng Việt năm 2020, 2021 và 2022. Chưa thấy gói News 2024 tiếng Việt trong danh mục này. | Giữ để tham khảo. Nếu thiết kế phép thử riêng, ghi rõ năm của từng gói để khi diễn giải kết quả có thể tính đến khác biệt về thời điểm thu thập. |
| Universal Dependencies r2.19 | Bốn kho đã tải có từ 14.353 đến 17.662 câu mỗi tiếng. Bộ tiếng Việt chính thức Vietnamese-VTB có 3.323 câu tin tức và giấy phép CC BY-SA 4.0. | Giữ để tham khảo. Nếu dùng để kiểm thử đủ 5 tiếng, thêm Vietnamese-VTB, lọc trùng với tập huấn luyện rồi lấy cùng số câu mỗi tiếng theo số câu hợp lệ thấp nhất. |

Nếu gộp nguyên bốn gói Leipzig vào 10 CSV hiện có, mỗi tiếng Anh, Đức, Pháp và Tây Ban Nha sẽ có 41.000 bản ghi đầu vào, còn tiếng Việt có 11.000. Các số này tính trước lọc và cắt, gồm cả đoạn WiLI và câu từ các nguồn khác.

[Danh mục Leipzig tiếng Việt](https://cls.wortschatz-leipzig.de/en?corpusLanguage=vie) · [Universal Dependencies Vietnamese-VTB](https://universaldependencies.org/treebanks/vi_vtb/) · [Manifest tải nguồn bổ sung](download_manifest_bo_sung.json)
