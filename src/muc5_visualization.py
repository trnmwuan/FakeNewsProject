"""
=============================================================================
  TRỰC QUAN HÓA DỮ LIỆU & KẾT QUẢ
=============================================================================
"""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PREDICTIONS_PATH = os.path.join(PROJECT_ROOT, "output_charts", "predictions.csv")
CHART_DIR = os.path.join(PROJECT_ROOT, "output_charts")

def run_muc5():
    print("\n" + "=" * 60)
    print(" BẮT ĐẦU : TRỰC QUAN HÓA KẾT QUẢ (BIỂU ĐỒ)")
    print("=" * 60)
    
    if not os.path.exists(OUTPUT_PREDICTIONS_PATH):
        print(f"  ✗ LỖI: Không tìm thấy file {OUTPUT_PREDICTIONS_PATH}. Hãy chạy Mục 4 trước!")
        return

    try:
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import confusion_matrix, classification_report
    except ImportError:
        print("  ✗ LỖI: Thiếu thư viện vẽ biểu đồ. Hãy gõ lệnh sau vào Terminal:")
        print("    pip install pandas matplotlib seaborn scikit-learn")
        return

    print("  -> Đang đọc kết quả từ Mục 4...")
    df = pd.read_csv(OUTPUT_PREDICTIONS_PATH)
    
    # Đảm bảo thư mục lưu biểu đồ tồn tại
    os.makedirs(CHART_DIR, exist_ok=True)
    
    # 1. Vẽ biểu đồ phân bố Nhãn (Pie Chart)
    print("  [1/2] Vẽ biểu đồ phân bố nhãn (Real vs Fake)...")
    plt.figure(figsize=(6, 6))
    label_counts = df['label'].value_counts()
    plt.pie(label_counts, labels=["Fake (0)", "Real (1)"], autopct='%1.1f%%', colors=['#ff9999','#66b3ff'])
    plt.title("Tỷ lệ phân bố dữ liệu Tin Giả vs Tin Thật (Tập Test)")
    pie_path = os.path.join(CHART_DIR, "label_distribution.png")
    plt.savefig(pie_path)
    plt.close()
    
    # 2. Vẽ Ma trận nhầm lẫn (Confusion Matrix)
    print("  [2/2] Vẽ Ma trận nhầm lẫn (Confusion Matrix)...")
    plt.figure(figsize=(7, 5))
    cm = confusion_matrix(df['label'], df['prediction'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Đoán Fake", "Đoán Real"], yticklabels=["Thật sự Fake", "Thật sự Real"])
    plt.title("Ma trận nhầm lẫn (Confusion Matrix)")
    plt.xlabel("Dự đoán của AI")
    plt.ylabel("Thực tế")
    cm_path = os.path.join(CHART_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()
    
    # In báo cáo chữ ra Terminal
    print("\n  -> Báo cáo chi tiết (Classification Report):")
    print(classification_report(df['label'], df['prediction'], target_names=['Fake', 'Real']))
    
    print("\n  ✓ HOÀN THÀNH MỤC 5!")
    print(f"  Các biểu đồ đã được xuất ra thư mục: {CHART_DIR}")
    print(f"  - {pie_path}")
    print(f"  - {cm_path}")

if __name__ == "__main__":
    run_muc5()
