# Khảo sát VietMix

## 9. Cấu trúc

Đã kiểm tra toàn bộ 1.002 bản ghi JSON hiển thị trong [bản xem của kho VietMix chính thức](https://huggingface.co/datasets/razent/vietmix/blob/main/vietmix_test_set.jsonl). Mỗi bản ghi có đúng hai trường dạng chuỗi. `vi` chứa bài đăng pha Việt–Anh và `en` chứa bản dịch tiếng Anh. Tập phát hành là `test` cho dịch máy. Quyền xem kho đã hoạt động. Trình duyệt từ chối quyền lưu xuống máy nên tệp JSONL gốc chưa nằm trong thư mục `dataset`.

## 10. Thống kê mẫu và nhãn

Có 1.002 cặp có đủ hai trường, 0 cặp trùng sau NFC và gộp khoảng trắng, 0 dòng JSON lỗi. Bản xem hiển thị một dòng trắng cuối sau 1.002 bản ghi. Bản phát hành không có trường token hoặc nhãn theo từng token, nên chưa có số lượng token `vi` và `en` được gắn nhãn. Bảng bàn giao ghi số liệu đo được từ bản xem, dùng cùng quy ước độ dài với phần đơn ngữ. Bốn ngôn ngữ đơn ngữ đều có 1.000 bản ghi mỗi nhãn trong WiLI và 10.000 bản ghi mỗi nhãn trong Tatoeba.

## 11. Độ dài, bất thường và quy chuẩn cắt

- Mỗi mảnh cách nhau bằng khoảng trắng, có chữ hoặc số, tính một đơn vị. Trung bình mỗi trường `vi` có 32,23 đơn vị và mỗi trường `en` có 29,99 đơn vị. Khi tách thử theo dấu kết câu và xuống dòng, trung bình lần lượt là 19,92 và 12,94 đơn vị mỗi câu hoặc đoạn. Các số này phụ thuộc quy tắc tách.
- Có 3 trường `vi` và 4 trường `en` trên 100 đơn vị. Có 24 phần `vi` và 88 phần `en` dưới 2 đơn vị sau tách thử. Dùng độ dài để đưa vào rà soát ranh giới câu. Bản xem có 68 trường `en` xuống dòng nội bộ.
- Số trường có ký tự thay thế hoặc ký tự điều khiển bất thường là 0. U+200D xuất hiện 34 lượt trong trường `vi` và một lượt trong `en`, đều là ký tự nối emoji. Giữ nguyên ký tự trong các chuỗi emoji này.
- Chuẩn hóa NFC, giữ dấu tiếng Việt và giữ ID hoặc số dòng để truy vết. Với tập đơn ngữ đã chốt, cắt 2–3 hoặc 4–6 đơn vị liền nhau trong một câu và giữ cả câu từ 7 đơn vị ở mức `full`. Giữ cặp `vi`/`en` và tập test VietMix cho kiểm thử dịch. Nếu tạo đoạn cắt để khảo sát nhận diện ngôn ngữ, giữ liên kết với bản ghi gốc và rà nhãn token riêng.
