"""
=============================================================================
  TIỀN XỬ LÝ & LƯU TRỮ DỮ LIỆU LỚN
=============================================================================
"""
import os
from pyspark.sql.functions import col, lit, concat, lower, regexp_replace, trim, length
from pyspark.sql.types import IntegerType

# Cấu hình HDFS mô phỏng
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "dataset")
WELFAKE_FULL_PATH = os.path.join(DATA_DIR, "WELFake_Cleaned_Full.csv")
WELFAKE_DATASET_PATH = os.path.join(DATA_DIR, "WELFake_Dataset.csv")
LOCAL_SIMULATED_HDFS = os.path.join(PROJECT_ROOT, "hdfs_simulated", "cleaned_data")

def run_muc3(spark):
    print("=" * 60)
    print(" BẮT ĐẦU: TIỀN XỬ LÝ & LƯU TRỮ HDFS")
    print("=" * 60)
    
    # 1. Đọc dữ liệu (từ Mục 2)
    print("[1/3] Đang nạp dữ liệu thô...")
    df1 = spark.read.csv(WELFAKE_FULL_PATH, header=True, inferSchema=True, multiLine=True, escape='"')
    df2 = spark.read.csv(WELFAKE_DATASET_PATH, header=True, inferSchema=True, multiLine=True, escape='"')
    
    df1 = df1.select("title", "text", col("label").cast(IntegerType()))
    df2 = df2.select("title", "text", col("label").cast(IntegerType()))
    
    df_raw = df1.unionByName(df2, allowMissingColumns=True).filter(col("label").isNotNull())
    print(f"  -> Tổng dữ liệu gốc: {df_raw.count():,} bản ghi")

    # 2. Tiền xử lý
    print("[2/3] Đang làm sạch dữ liệu (Xóa ký tự lạ, URL, nối chữ)...")
    df = df_raw.withColumn("content", concat(col("title"), lit(" "), col("text")))
    df = df.withColumn("content", lower(col("content")))
    df = df.withColumn("content", regexp_replace(col("content"), r"http\S+|www\.\S+", ""))
    df = df.withColumn("content", regexp_replace(col("content"), r"[^a-zA-Z\s]", ""))
    df = df.withColumn("content", trim(regexp_replace(col("content"), r"\s+", " ")))
    df_clean = df.filter(col("content").isNotNull()).filter(length(col("content")) > 10).dropDuplicates(["content"])
    
    df_final = df_clean.select("content", "label")
    print(f"  -> Số bản ghi sạch: {df_final.count():,} bản ghi")

    # 3. Lưu vào HDFS (dạng Parquet) và đọc lên
    print("[3/3] Đang lưu xuống HDFS (Parquet) và đọc ngược lại...")
    df_final.write.mode("overwrite").parquet(LOCAL_SIMULATED_HDFS)
    
    df_distributed = spark.read.parquet(LOCAL_SIMULATED_HDFS)
    print("  -> Đã lưu và đọc thành công từ hệ thống phân tán (Parquet)!")
    
    return df_distributed
