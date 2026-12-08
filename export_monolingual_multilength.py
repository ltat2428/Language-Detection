
import pandas as pd
from pathlib import Path

# 1. Khai báo cấu hình
languages = ["en", "de", "es", "fr", "vi"]
length_types = ["very_short", "short", "full"]

SAMPLES_PER_GROUP = 1000

# 2. Tìm file balanced_dataset.csv
project_folder = Path(__file__).resolve().parent

files = list(project_folder.rglob("balanced_dataset.csv"))

if not files:
    raise FileNotFoundError(
        "Không tìm thấy balanced_dataset.csv!"
    )

if len(files) > 1:
    raise RuntimeError(
        "Tìm thấy nhiều file balanced_dataset.csv. "
        "Hãy kiểm tra lại thư mục dữ liệu."
    )

input_file = files[0]

print("Đã tìm thấy file:", input_file)

# 3. Đọc dữ liệu
data = pd.read_csv(
    input_file,
    encoding="utf-8-sig"
)

# 4. Kiểm tra các cột cần thiết
required_columns = [
    "text",
    "label",
    "length_type",
    "origin_id"
]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(f"Thiếu cột dữ liệu: {column}")

# 5. Giữ lại dữ liệu cần thiết
final_data = data[required_columns].copy()

# 6. Làm sạch dữ liệu
final_data = final_data.dropna(
    subset=required_columns
).copy()

final_data["text"] = (
    final_data["text"].astype(str).str.strip()
)

final_data["label"] = (
    final_data["label"].astype(str).str.strip().str.lower()
)

final_data["length_type"] = (
    final_data["length_type"].astype(str).str.strip()
)

final_data = final_data[
    final_data["text"] != ""
].copy()

# 7. Kiểm tra 5 ngôn ngữ
actual_languages = sorted(
    final_data["label"].unique()
)

if actual_languages != sorted(languages):
    raise ValueError(
        f"Danh sách ngôn ngữ không đúng: {actual_languages}"
    )

# 8. Kiểm tra 3 loại độ dài
actual_lengths = sorted(
    final_data["length_type"].unique()
)

if actual_lengths != sorted(length_types):
    raise ValueError(
        f"Danh sách độ dài không đúng: {actual_lengths}"
    )

# 9. Kiểm tra số lượng mẫu từng nhóm
check = (
    final_data.groupby(["label", "length_type"])
    .size()
    .unstack(fill_value=0)
    .reindex(
        index=languages,
        columns=length_types,
        fill_value=0
    )
)

print("\n===== KIỂM TRA SỐ LƯỢNG MẪU =====")
print(check)

if not (check == SAMPLES_PER_GROUP).all().all():
    raise ValueError(
        "Không đủ 1000 mẫu cho mỗi nhóm!"
    )

# 10. Xuất file có origin_id
output_origin = (
    input_file.parent / "monolingual_multilength_with_origin.csv"
)

final_data.to_csv(
    output_origin,
    index=False,
    encoding="utf-8-sig"
)

# 11. Xuất file chính thức chỉ có 3 cột
output_file = (
    input_file.parent / "monolingual_multilength.csv"
)

final_data[["text", "label", "length_type"]].to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

# 12. Kiểm tra kết quả
print("\n===== XUẤT FILE THÀNH CÔNG =====")

print("File chính thức:", output_file)
print("File giữ origin_id:", output_origin)

print("\nTổng số mẫu:", len(final_data))

print("\nCác cột file chính thức:")
print(["text", "label", "length_type"])

print("\nSố lượng mẫu theo ngôn ngữ:")
print(final_data["label"].value_counts().sort_index())

print("\nSố lượng mẫu theo ngôn ngữ và độ dài:")
print(check)

print("\nSố câu gốc được giữ lại:")
print(final_data["origin_id"].nunique())

print("\n5 dòng dữ liệu đầu tiên:")
print(final_data.head())

print(
    "\nTất cả 15 nhóm đều đủ 1000 mẫu:",
    (check == SAMPLES_PER_GROUP).all().all()
)
