"""
=============================================================================
  PHÂN TÍCH DỮ LIỆU BẰNG SPARK (MACHINE LEARNING)
=============================================================================
"""
import os
import time
from pyspark.ml import Pipeline
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, "output_charts", "predictions.csv")

def run_muc4(df):
    print("\n" + "=" * 60)
    print(" BẮT ĐẦU : HỌC MÁY VỚI APACHE SPARK")
    print("=" * 60)
    
    # 1. Trích xuất đặc trưng TF-IDF
    print("[1/2] Đang xây dựng Pipeline xử lý ngôn ngữ tự nhiên (TF-IDF)...")
    tokenizer = Tokenizer(inputCol="content", outputCol="words")
    stopwords_remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
    # Số chiều băm giảm xuống một chút để chạy nhẹ hơn trên máy local
    hashing_tf = HashingTF(inputCol="filtered_words", outputCol="raw_features", numFeatures=10000)
    idf = IDF(inputCol="raw_features", outputCol="features")
    
    # 2. Huấn luyện mô hình
    print("[2/2] Đang chia tập dữ liệu (80% Train, 20% Test) và huấn luyện...")
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    
    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=10)
    pipeline_lr = Pipeline(stages=[tokenizer, stopwords_remover, hashing_tf, idf, lr])
    
    start_time = time.time()
    model_lr = pipeline_lr.fit(train_df)
    print(f"  -> Huấn luyện xong Logistic Regression trong {time.time() - start_time:.1f}s")
    
    print("  -> Đang chạy dự đoán trên tập Test...")
    predictions = model_lr.transform(test_df)
    
    # Đánh giá
    evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    accuracy = evaluator.evaluate(predictions)
    
    print("\n" + "*" * 50)
    print(f" ĐỘ CHÍNH XÁC (ACCURACY) CỦA MÔ HÌNH: {accuracy * 100:.2f}%")
    print("*" * 50)
    
    # Xuất file CSV nhỏ để dùng cho biểu đồ Mục 5
    print("\n[ĐANG XUẤT KẾT QUẢ CHO MỤC 5 VẼ BIỂU ĐỒ]")
    # Chỉ lấy label và prediction ra dạng CSV pandas-readable
    # Vì kết quả Spark to, ta xuất bằng cách collect() ghi bằng pandas cho tiện
    try:
        import pandas as pd
        os.makedirs(os.path.dirname(OUTPUT_PREDICTIONS_PATH), exist_ok=True)
        pdf = predictions.select("label", "prediction").toPandas()
        pdf.to_csv(OUTPUT_PREDICTIONS_PATH, index=False)
        print(f"  -> Đã lưu kết quả dự đoán tại: {OUTPUT_PREDICTIONS_PATH}")
    except ImportError:
        print("  -> Cảnh báo: Bạn chưa cài 'pandas'. Vui lòng cài đặt để xuất file vẽ biểu đồ.")
        
    return model_lr
