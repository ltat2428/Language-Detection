
import pandas as pd
import random
from pathlib import Path

# 1. Khai báo cấu hình
languages = ["en", "de", "es", "fr", "vi"]
length_types = ["very_short", "short", "full"]

SAMPLES_PER_GROUP = 1000

random.seed(42)

# 2. Tìm file dữ liệu đã gộp
project_dir = Path(__file__).resolve().parent

data_files = list(project_dir.rglob("combined_dataset.csv"))

if not data_files:
    raise FileNotFoundError(
        "Không tìm thấy combined_dataset.csv!"
    )

if len(data_files) > 1:
    raise RuntimeError(
        "Tìm thấy nhiều file combined_dataset.csv. "
        "Hãy kiểm tra lại thư mục dữ liệu."
    )

data_path = data_files[0]

data = pd.read_csv(data_path, encoding="utf-8-sig")

print("Đã đọc dữ liệu:", data_path)
print("Tổng số mẫu ban đầu:", len(data))

# 3. Kiểm tra dữ liệu đầu vào
required_columns = ["text", "label", "source"]

for column in required_columns:
    if column not in data.columns:
        raise ValueError(f"Thiếu cột dữ liệu: {column}")

data = data.dropna(subset=["text", "label", "source"]).copy()

data["text"] = data["text"].astype(str).str.strip()
data["label"] = data["label"].astype(str).str.strip().str.lower()

data = data[data["text"] != ""].copy()

if set(data["label"].unique()) != set(languages):
    raise ValueError("Dữ liệu không đủ hoặc sai nhãn 5 ngôn ngữ!")

# Giữ mã định danh cho từng câu gốc
data = data.reset_index(drop=True)
data["origin_id"] = data.index

print("\nSố lượng mẫu theo ngôn ngữ:")
print(data["label"].value_counts().sort_index())

# 4. Hàm cắt câu thành các đoạn nhỏ
def cut_sentence(sentence):

    words = str(sentence).split()
    n = len(words)

    results = []

    # Cấp độ rất ngắn: 2-3 đơn vị cách nhau bằng dấu cách
    if n >= 2:
        length = random.randint(2, min(3, n))
        start = random.randint(0, n - length)

        segment = " ".join(words[start:start + length])

        results.append({
            "text": segment,
            "length_type": "very_short"
        })

    # Cấp độ ngắn: 4-6 đơn vị cách nhau bằng dấu cách
    if n >= 4:
        length = random.randint(4, min(6, n))
        start = random.randint(0, n - length)

        segment = " ".join(words[start:start + length])

        results.append({
            "text": segment,
            "length_type": "short"
        })

    # Cấp độ đầy đủ: giữ nguyên câu từ 7 đơn vị trở lên
    if n >= 7:
        results.append({
            "text": str(sentence),
            "length_type": "full"
        })

    return results


# 5. Áp dụng phân đoạn cho toàn bộ dữ liệu
segmented_data = []

for row in data.itertuples(index=False):

    segments = cut_sentence(row.text)

    for item in segments:
        segmented_data.append({
            "text": item["text"],
            "label": row.label,
            "source": row.source,
            "length_type": item["length_type"],
            "origin_id": row.origin_id
        })

segmented_df = pd.DataFrame(segmented_data)

if segmented_df.empty:
    raise ValueError("Không tạo được đoạn văn bản nào!")

# 6. Kiểm tra kết quả phân đoạn
print("\n===== KẾT QUẢ PHÂN ĐOẠN =====")

print("Tổng số đoạn văn bản:", len(segmented_df))

print("\nSố lượng theo ngôn ngữ:")
print(segmented_df["label"].value_counts().sort_index())

print("\nSố lượng theo cấp độ:")
print(segmented_df["length_type"].value_counts())

print("\nSố lượng theo ngôn ngữ và cấp độ:")

print(
    segmented_df.groupby(["label", "length_type"])
    .size()
    .unstack(fill_value=0)
)

print("\n5 dòng dữ liệu đầu tiên:")
print(segmented_df.head())

# 7. Lưu dữ liệu sau phân đoạn
output_path = data_path.parent / "segmented_dataset.csv"

segmented_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu dữ liệu tại:", output_path)

# 8. Kiểm tra số lượng trước khi cân bằng
print("\n===== TRƯỚC KHI CÂN BẰNG =====")

counts = segmented_df.groupby(
    ["label", "length_type"]
).size()

expected_groups = pd.MultiIndex.from_product(
    [languages, length_types],
    names=["label", "length_type"]
)

counts = counts.reindex(expected_groups, fill_value=0)

print(counts.unstack(fill_value=0))

# 9. Kiểm tra điều kiện cân bằng
if (counts < SAMPLES_PER_GROUP).any():

    print("\nKhông đủ dữ liệu để lấy 1000 mẫu cho mỗi nhóm!")

    print(counts[counts < SAMPLES_PER_GROUP])

    raise ValueError(
        "Hãy kiểm tra dữ liệu trước khi cân bằng."
    )

# 10. Lấy ngẫu nhiên 1000 mẫu cho mỗi nhóm
balanced_df = (
    segmented_df
    .groupby(["label", "length_type"], group_keys=False)
    .sample(n=SAMPLES_PER_GROUP, random_state=42)
    .reset_index(drop=True)
)

# 11. Kiểm tra kết quả sau cân bằng
print("\n===== KẾT QUẢ SAU KHI CÂN BẰNG =====")

check = (
    balanced_df.groupby(["label", "length_type"])
    .size()
    .unstack(fill_value=0)
    .reindex(index=languages, columns=length_types, fill_value=0)
)

print(check)

print("\nTổng số mẫu:", len(balanced_df))

# 12. Lưu dữ liệu đã cân bằng
balanced_path = data_path.parent / "balanced_dataset.csv"

balanced_df.to_csv(
    balanced_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu dữ liệu cân bằng tại:", balanced_path)

print("\n===== KIỂM TRA CUỐI CÙNG =====")

print(
    "Tất cả nhóm đều đủ 1000 mẫu:",
    (check == SAMPLES_PER_GROUP).all().all()
)

print(
    "Số câu gốc được giữ lại:",
    balanced_df["origin_id"].nunique()
)
