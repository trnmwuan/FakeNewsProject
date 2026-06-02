"""
=============================================================================
  FAKE NEWS DETECTION 
  Nhóm 7 - Big Data
=============================================================================
"""
import sys
import os

# Cấu hình HADOOP_HOME và thêm thư mục bin vào PATH để load được hadoop.dll
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
hadoop_home = os.path.join(PROJECT_ROOT, "hadoop_env")
os.environ["HADOOP_HOME"] = hadoop_home
os.environ["PATH"] = os.path.join(hadoop_home, "bin") + os.pathsep + os.environ.get("PATH", "")

from pyspark.sql import SparkSession

# Import các file xử lý từ thư mục src/
from src.muc3_preprocessing_hdfs import run_muc3
from src.muc4_spark_ml import run_muc4
from src.muc5_visualization import run_muc5

def create_spark_session():
    spark = SparkSession.builder \
        .appName("FakeNews_Full_Pipeline") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark

def main():
    print("\n╔" + "═" * 68 + "╗")
    print("║" + " FAKE NEWS DETECTION ".center(68) + "║")
    print("╚" + "═" * 68 + "╝")
    
    spark = create_spark_session()
    try:
        # ================== MỤC 3 ==================
        df_distributed = run_muc3(spark)
        
        # ================== MỤC 4 ==================
        model = run_muc4(df_distributed)
        
        # ================== MỤC 5 ==================
        # Không cần dùng biến spark cho bước vẽ biểu đồ, 
        # mục 5 tự đọc file CSV và vẽ.
        run_muc5()
        
    except Exception as e:
        print(f"\n  ✗ ĐÃ XẢY RA LỖI: {e}")
        import traceback
        traceback.print_exc()
    finally:
        spark.stop()

if __name__ == "__main__":
    main()
