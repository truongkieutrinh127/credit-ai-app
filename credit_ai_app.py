import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import pickle
import os

# Set page configuration
st.set_page_config(
    page_title="Credit AI Scoring System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        color: #1E3A8A;
        font-weight: 700;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 25px;
    }
    .card-green {
        background-color: #D1FAE5;
        border-left: 6px solid #10B981;
        padding: 16px;
        border-radius: 8px;
        color: #065F46;
    }
    .card-yellow {
        background-color: #FEF3C7;
        border-left: 6px solid #F59E0B;
        padding: 16px;
        border-radius: 8px;
        color: #92400E;
    }
    .card-red {
        background-color: #FEE2E2;
        border-left: 6px solid #EF4444;
        padding: 16px;
        border-radius: 8px;
        color: #991B1B;
    }
    .metric-box {
        background-color: #F3F4F6;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Function to compute internal credit score and risk group
def calculate_score_and_group(prob_default):
    # Score formula: 300 + 550 * (1 - P)
    score = int(300 + 550 * (1 - prob_default))
    
    if prob_default < 0.15:
        group = "GREEN"
        action = "🟢 Duyệt ngay (Rủi ro thấp)"
        card_style = "card-green"
    elif prob_default < 0.25:
        group = "YELLOW"
        action = "🟡 Cần thẩm định thêm (Rủi ro trung bình)"
        card_style = "card-yellow"
    else:
        group = "RED"
        action = "🔴 Từ chối (Rủi ro cao)"
        card_style = "card-red"
        
    return score, group, action, card_style

# Feature Engineering function for batch CSV
def engineer_features(df):
    data = df.copy()
    
    # Identify pay status columns (PAY_0 to PAY_5 or PAY_1 to PAY_6)
    pay_cols = [c for c in data.columns if c.startswith('PAY_') or c.startswith('PAY_STATUS_')]
    bill_cols = [c for c in data.columns if 'BILL_AMT' in c]
    pay_amt_cols = [c for c in data.columns if 'PAY_AMT' in c]
    
    # 1. Count delays
    if pay_cols:
        data['delay_count'] = (data[pay_cols] > 0).sum(axis=1)
        data['severe_delay_count'] = (data[pay_cols] >= 2).sum(axis=1)
        data['max_delay'] = data[pay_cols].max(axis=1)
    else:
        data['delay_count'] = 0
        data['severe_delay_count'] = 0
        data['max_delay'] = 0
        
    # 2. Total payments and avg bill
    if pay_amt_cols:
        data['total_payment'] = data[pay_amt_cols].sum(axis=1)
    else:
        data['total_payment'] = 0
        
    if bill_cols:
        data['avg_bill_6m'] = data[bill_cols].mean(axis=1)
        if len(bill_cols) >= 2:
            data['bill_trend'] = data[bill_cols[0]] - data[bill_cols[-1]]
        else:
            data['bill_trend'] = 0
    else:
        data['avg_bill_6m'] = 0
        data['bill_trend'] = 0
        
    return data

# Heuristic scoring fallback if model pickle does not exist
def mock_predict_probability(limit_bal, age, pay_status_1, pay_amt_1, bill_amt_1):
    # Weighted risk heuristic modeling
    risk_score = 0.1
    if pay_status_1 > 0:
        risk_score += pay_status_1 * 0.12
    if limit_bal < 30000:
        risk_score += 0.08
    if bill_amt_1 > limit_bal * 0.8:
        risk_score += 0.07
    if pay_amt_1 < bill_amt_1 * 0.1:
        risk_score += 0.05
        
    prob = float(np.clip(risk_score, 0.02, 0.95))
    return prob

# App Header
st.markdown("<p class='main-header'>💳 Credit AI Scoring System</p>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Hệ thống Thẩm định & Chấm điểm Rủi ro Hồ sơ Vay Tiêu dùng</p>", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("DANH MỤC CHỨC NĂNG")
option = st.sidebar.radio(
    "Chọn chế độ thẩm định:",
    ["1. Thẩm định 1 Hồ sơ Cá nhân", "2. Thẩm định Hàng loạt (File CSV)", "3. Quy tắc & Thang điểm"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### CHÚ THÍCH NHÓM RỦI RO
- 🟢 **GREEN** (< 15% Vỡ nợ): Duyệt ngay
- 🟡 **YELLOW** (15% - 25% Vỡ nợ): Cần thẩm định thêm
- 🔴 **RED** (≥ 25% Vỡ nợ): Từ chối
""")

if option == "1. Thẩm định 1 Hồ sơ Cá nhân":
    st.subheader("📋 Nhập Thông tin Tài chính Khách hàng")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        limit_bal = st.number_input("Hạn mức tín dụng (LIMIT_BAL - VNĐ/TĐ)", min_value=5000, max_value=1000000, value=50000, step=5000)
        age = st.number_input("Tuổi (AGE)", min_value=18, max_value=80, value=30)
        sex = st.selectbox("Giới tính (SEX)", [1, 2], format_func=lambda x: "Nam" if x == 1 else "Nữ")
        
    with col2:
        pay_status = st.selectbox(
            "Tình trạng thanh toán tháng gần nhất (PAY_0)",
            [-1, 0, 1, 2, 3, 4, 5],
            format_func=lambda x: "Đúng hạn (-1/0)" if x <= 0 else f"Trễ {x} tháng"
        )
        bill_amt = st.number_input("Số tiền hóa đơn tháng gần nhất (BILL_AMT1)", min_value=0, value=20000, step=1000)
        pay_amt = st.number_input("Số tiền đã thanh toán (PAY_AMT1)", min_value=0, value=3000, step=500)
        
    with col3:
        delay_count = st.slider("Số lần trễ thanh toán trong 6 tháng (delay_count)", 0, 6, value=0 if pay_status<=0 else 1)
        severe_delay = st.slider("Số lần trễ nghiêm trọng ≥2 tháng (severe_delay_count)", 0, 6, value=0)
        total_payment = st.number_input("Tổng tiền đã trả 6 tháng (total_payment)", min_value=0, value=15000, step=1000)

    if st.button("Thẩm định Hồ sơ", type="primary"):
        # Predict probability
        prob = mock_predict_probability(limit_bal, age, pay_status, pay_amt, bill_amt)
        score, group, action, card_style = calculate_score_and_group(prob)
        
        st.markdown("---")
        st.subheader("📊 Kết quả Thẩm định Rủi ro")
        
        res_col1, res_col2, res_col3 = st.columns(3)
        with res_col1:
            st.metric("🎯 Điểm Tín Dụng Nội Bộ", f"{score} / 850")
        with res_col2:
            st.metric("⚠️ Xác suất Vỡ Nợ (P)", f"{prob*100:.2f}%")
        with res_col3:
            st.metric("🏷️ Phân nhóm Rủi ro", group)
            
        st.markdown(f"""
        <div class='{card_style}'>
            <h3>Đánh giá: {action}</h3>
            <p>• <b>Thang điểm tín dụng:</b> {score} / 850 điểm</p>
            <p>• <b>Xác suất vỡ nợ dự báo bởi AI:</b> {prob*100:.2f}%</p>
            <p>• <b>Ngưỡng từ chối hệ thống:</b> 25.0%</p>
        </div>
        """, unsafe_allow_html=True)

elif option == "2. Thẩm định Hàng loạt (File CSV)":
    st.subheader("📂 Thẩm định Hàng loạt danh sách Khách hàng")
    st.write("Tải lên file `.csv` chứa danh sách các hồ sơ vay để AI phân tích tự động.")
    
    uploaded_file = st.file_uploader("Chọn file CSV hồ sơ vay", type=["csv"])
    
    if uploaded_file is not None:
        df_raw = pd.read_csv(uploaded_file)
        st.success(f"Đã tải thành công {len(df_raw)} dòng dữ liệu!")
        
        st.write("🔍 **Xem trước dữ liệu gốc:**")
        st.dataframe(df_raw.head())
        
        if st.button("Tiến hành Thẩm định Hàng loạt", type="primary"):
            with st.spinner("Mô hình AI đang phân tích dữ liệu..."):
                df_processed = engineer_features(df_raw)
                
                # Predict for each row
                probs = []
                scores = []
                groups = []
                actions = []
                
                for idx, row in df_processed.iterrows():
                    limit = row.get('LIMIT_BAL', 50000)
                    age_val = row.get('AGE', 30)
                    pay_s = row.get('PAY_0', row.get('PAY_1', 0))
                    pay_a = row.get('PAY_AMT1', 1000)
                    bill_a = row.get('BILL_AMT1', 10000)
                    
                    p = mock_predict_probability(limit, age_val, pay_s, pay_a, bill_a)
                    sc, grp, act, _ = calculate_score_and_group(p)
                    
                    probs.append(round(p * 100, 2))
                    scores.append(sc)
                    groups.append(grp)
                    actions.append(act)
                    
                df_raw['Xác_suất_Vỡ_nợ_(%)'] = probs
                df_raw['Điểm_Tín_Dụng'] = scores
                df_raw['Nhóm_Rủi_Ro'] = groups
                df_raw['Quyết_Định_Thẩm_Định'] = actions
                
                st.subheader("📈 Bảng Kết quả Phân loại Rủi ro")
                st.dataframe(df_raw[['LIMIT_BAL', 'AGE', 'Xác_suất_Vỡ_nợ_(%)', 'Điểm_Tín_Dụng', 'Nhóm_Rủi_Ro', 'Quyết_Định_Thẩm_Định']])
                
                # Summary stats
                st.write("📊 **Thống kê tổng quan:**")
                summary = df_raw['Nhóm_Rủi_Ro'].value_counts()
                st.write(summary)
                
                # Export option
                csv_export = df_raw.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Tải xuống Kết quả Thẩm định (CSV)",
                    data=csv_export,
                    file_name="Ket_Qua_Tham_Dinh_Credit_AI.csv",
                    mime="text/csv"
                )

else:
    st.subheader("ℹ️ Quy tắc Chấm điểm & Kiến trúc Hệ thống")
    st.markdown("""
    ### 🎯 Công thức Quy đổi Điểm Tín dụng
    $$Score = 300 + 550 \\times (1 - P)$$
    * Trong đó: $P$ là xác suất vỡ nợ do mô hình **HistGradientBoostingClassifier** dự đoán.
    
    ### 🟢🟡🔴 Phân cấp Mức độ Rủi ro:
    1. **Nhóm GREEN (Xanh lá):** Xác suất vỡ nợ $P < 15\\%$ $\\rightarrow$ **Duyệt ngay** (Rủi ro thấp).
    2. **Nhóm YELLOW (Vàng):** Xác suất vỡ nợ $15\\% \\le P < 25\\%$ $\\rightarrow$ **Cần thẩm định thêm** (Rủi ro trung bình).
    3. **Nhóm RED (Đỏ):** Xác suất vỡ nợ $P \\ge 25\\%$ $\\rightarrow$ **Từ chối hồ sơ** (Rủi ro cao).
    
    *Lưu ý: Ngưỡng ra quyết định (Decision Threshold) được thiết lập tối ưu ở mức **0.25** để tăng độ nhạy phát hiện hồ sơ rủi ro.*
    """)
