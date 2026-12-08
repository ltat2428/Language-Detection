
import pandas as pd
from pathlib import Path

# 1. Khai báo ngôn ngữ và nguồn dữ liệu
languages = ["en", "de", "es", "fr", "vi"]
sources = ["wili", "tatoeba"]

# 2. Tìm thư mục prepared
project_dir = Path(__file__).resolve().parent

matches = [
    p for p in project_dir.rglob("prepared")
    if all(
        (p / source / f"{language}.csv").is_file()
        for source in sources
        for language in languages
    )
]

if not matches:
    raise FileNotFoundError(
        "Không tìm thấy thư mục prepared chứa đủ 10 file CSV!"
    )

if len(matches) > 1:
    raise RuntimeError(
        "Tìm thấy nhiều thư mục prepared. "
        "Hãy kiểm tra lại đường dẫn dữ liệu."
    )

base_path = matches[0]

print("Đã tìm thấy dữ liệu:", base_path)

# 3. Đọc dữ liệu từ các file CSV
datasets = []

for source in sources:
    for language in languages:

        file_path = base_path / source / f"{language}.csv"

        df = pd.read_csv(
            file_path,
            encoding="utf-8-sig"
        )

        # Kiểm tra các cột bắt buộc
        required_columns = {"text", "label"}

        if not required_columns.issubset(df.columns):
            raise ValueError(
                f"File thiếu cột text hoặc label: {file_path}"
            )

        # Chỉ giữ lại các cột cần thiết
        df = df[["text", "label"]].copy()

        # Chuẩn hóa nhãn
        df["label"] = (
            df["label"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        # Kiểm tra nhãn có khớp với tên file không
        if not (df["label"] == language).all():
            raise ValueError(
                f"Nhãn trong file {file_path} "
                f"không khớp với ngôn ngữ {language}!"
            )

        df["source"] = source

        datasets.append(df)

        print(
            f"{source.upper()} - {language}: "
            f"{len(df)} mẫu"
        )

# 4. Gộp tất cả dữ liệu
data = pd.concat(
    datasets,
    ignore_index=True
)

# 5. Làm sạch dữ liệu
before_cleaning = len(data)

data = data.dropna(
    subset=["text", "label"]
).copy()

data["text"] = data["text"].astype(str).str.strip()

data = data[data["text"] != ""].copy()

removed_samples = before_cleaning - len(data)

# 6. Kiểm tra kết quả
print("\n===== KẾT QUẢ GỘP DỮ LIỆU =====")

print("Tổng số mẫu:", len(data))
print("Số mẫu bị loại bỏ:", removed_samples)

print("\nSố lượng mẫu theo ngôn ngữ:")
print(data["label"].value_counts().sort_index())

print("\nSố lượng mẫu theo nguồn và ngôn ngữ:")
print(
    data.groupby(["source", "label"])
    .size()
    .unstack(fill_value=0)
)

# 7. Xuất file CSV
output_path = base_path.parent / "combined_dataset.csv"

data.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nĐã lưu dữ liệu tại:", output_path)

print("\n5 dòng dữ liệu đầu tiên:")
print(data.head())

print("\nTổng số mẫu:", len(data))

print("\nSố lượng mẫu theo ngôn ngữ:")
print(data["label"].value_counts().sort_index())

print("\nSố lượng mẫu theo nguồn và ngôn ngữ:")
print(data.groupby(["source", "label"]).size().unstack(fill_value=0))