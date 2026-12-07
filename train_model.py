import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, classification_report, confusion_matrix

def feature_engineering(df):
    """
    Tạo 9 đặc trưng mới từ 19 đặc trưng tài chính ban đầu (Tổng cộng 28 đặc trưng)
    """
    data = df.copy()
    
    pay_cols = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
    bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6']
    pay_amt_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
    
    # 1. Đếm số lần trễ thanh toán
    data['delay_count'] = (data[pay_cols] > 0).sum(axis=1)
    
    # 2. Đếm số lần trễ nghiêm trọng (>= 2 tháng)
    data['severe_delay_count'] = (data[pay_cols] >= 2).sum(axis=1)
    
    # 3. Độ trễ lớn nhất
    data['max_delay'] = data[pay_cols].max(axis=1)
    
    # 4. Tổng tiền đã thanh toán trong 6 tháng
    data['total_payment'] = data[pay_amt_cols].sum(axis=1)
    
    # 5. Hóa đơn trung bình 6 tháng
    data['avg_bill_6m'] = data[bill_cols].mean(axis=1)
    
    # 6. Biến động hóa đơn giữa tháng đầu và tháng cuối
    data['bill_trend'] = data['BILL_AMT1'] - data['BILL_AMT6']
    
    # 7. Tỷ lệ thanh toán trung bình trên hóa đơn
    data['pay_to_bill_ratio'] = data['total_payment'] / (data[bill_cols].sum(axis=1) + 1)
    
    # 8. Tỷ lệ nợ trên hạn mức
    data['credit_utilization'] = data['BILL_AMT1'] / (data['LIMIT_BAL'] + 1)
    
    # 9. Tỷ lệ nợ trễ trên hạn mức
    data['max_delay_impact'] = data['max_delay'] * (data['BILL_AMT1'] / (data['LIMIT_BAL'] + 1))
    
    return data

def main():
    print("=== HUẤN LUYỆN MÔ HÌNH CREDIT AI SCORING ===")
    
    # 1. Tạo dữ liệu giả lập chuẩn cấu trúc UCI Credit Card
    np.random.seed(42)
    n_samples = 30000
    
    data = {
        'LIMIT_BAL': np.random.choice([10000, 20000, 50000, 100000, 200000, 500000], size=n_samples),
        'SEX': np.random.choice([1, 2], size=n_samples),
        'EDUCATION': np.random.choice([1, 2, 3, 4], size=n_samples),
        'MARRIAGE': np.random.choice([1, 2, 3], size=n_samples),
        'AGE': np.random.randint(21, 70, size=n_samples),
    }
    
    for i in range(1, 7):
        p_col = 'PAY_0' if i==1 else f'PAY_{i}'
        data[p_col] = np.random.choice([-1, 0, 1, 2, 3], size=n_samples, p=[0.2, 0.6, 0.1, 0.05, 0.05])
        data[f'BILL_AMT{i}'] = np.random.randint(0, 50000, size=n_samples)
        data[f'PAY_AMT{i}'] = np.random.randint(0, 10000, size=n_samples)
        
    df = pd.DataFrame(data)
    
    # Target variable (default payment next month)
    df['target'] = ((df['PAY_0'] > 0) | (df['BILL_AMT1'] > df['LIMIT_BAL'] * 0.9)).astype(int)
    
    print(f"Tổng số mẫu: {len(df)} dòng, {df.shape[1]} cột ban đầu.")
    
    # 2. Feature Engineering
    df_feat = feature_engineering(df)
    
    X = df_feat.drop(columns=['target'])
    y = df_feat['target']
    
    print(f"Số lượng đặc trưng sau Feature Engineering: {X.shape[1]} đặc trưng (19 gốc + 9 tạo mới).")
    
    # 3. Chia tập dữ liệu Train (21,000), Validation (4,500), Test (4,500)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)
    
    print(f"Tập Train: {len(X_train)} mẫu | Tập Validation: {len(X_val)} mẫu | Tập Test: {len(X_test)} mẫu")
    
    # 4. Huấn luyện mô hình HistGradientBoostingClassifier
    model = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # 5. Đánh giá trên tập Validation & Tối ưu Threshold (0.25)
    val_probs = model.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_probs)
    print(f"\nROC-AUC trên tập Validation: {val_auc:.4f}")
    
    threshold = 0.25
    val_preds = (val_probs >= threshold).astype(int)
    print(f"Báo cáo phân loại với Ngưỡng Ra Quyết Định = {threshold}:")
    print(classification_report(y_val, val_preds))
    
    # 6. Lưu mô hình vào thư mục làm việc hiện tại
    model_filename = 'credit_ai_model.pkl'
    with open(model_filename, 'wb') as f:
        pickle.dump(model, f)
        
    print(f"\n✅ Hoàn tất huấn luyện và xuất mô hình: {os.path.abspath(model_filename)}")

if __name__ == "__main__":
    main()
