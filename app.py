import streamlit as st
import pandas as pd
import re
import math
import os
from collections import defaultdict
from underthesea import word_tokenize

# --- CẤU HÌNH ĐƯỜNG DẪN ---
DATA_PATH = 'datavn.csv'
STOPWORDS_PATH = 'vietnamese-stopwords.txt'

# --- TIỀN XỬ LÝ ---
def clean_tokenize(text, stop_words):
    text = str(text).lower() [cite: 106-107]
    # Tách từ ghép tiếng Việt [cite: 106-108, 280-282]
    tokens = word_tokenize(text, format="chose")
    # Lọc nhiễu và từ dừng [cite: 98, 104-105]
    words = [w for w in tokens if re.match(r'^\w+$', w) and w not in stop_words]
    # Kỹ thuật Bigrams [cite: 280-282]
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words)-1)]
    return words + bigrams

class BetterNaiveBayes:
    def __init__(self, k=1.0):
        self.k = k # Hệ số làm mịn k [cite: 56-62]
        self.vocab = set()
        self.word_counts = {'spam': defaultdict(int), 'ham': defaultdict(int)}
        self.class_counts = {'spam': 0, 'ham': 0}

    def train(self, df, stop_words):
        self.vocab = set()
        self.word_counts = {'spam': defaultdict(int), 'ham': defaultdict(int)}
        self.class_counts = {'spam': 0, 'ham': 0}
        
        for _, row in df.iterrows():
            label = row['labels']
            tokens = clean_tokenize(row['texts_vi'], stop_words)
            self.class_counts[label] += 1
            for token in tokens:
                self.word_counts[label][token] += 1
                self.vocab.add(token)

    def classify(self, text, stop_words):
        tokens = clean_tokenize(text, stop_words)
        total = sum(self.class_counts.values())
        if total == 0: return 0.5
        
        # Sử dụng Log-space để tránh Underflow [cite: 33-36]
        log_p_s = math.log(self.class_counts['spam'] / total)
        log_p_h = math.log(self.class_counts['ham'] / total)

        n_s = sum(self.word_counts['spam'].values())
        n_h = sum(self.word_counts['ham'].values())
        v_size = len(self.vocab) # Kích thước từ vựng |V| [cite: 56-62]

        for token in tokens:
            if token in self.vocab:
                # Laplace Smoothing [cite: 56-62]
                log_p_s += math.log((self.word_counts['spam'][token] + self.k) / (n_s + self.k * v_size))
                log_p_h += math.log((self.word_counts['ham'][token] + self.k) / (n_h + self.k * v_size))

        max_log = max(log_p_s, log_p_h)
        prob_spam = math.exp(log_p_s - max_log)
        prob_ham = math.exp(log_p_h - max_log)
        return prob_spam / (prob_spam + prob_ham)

# --- QUẢN LÝ DỮ LIỆU ---
@st.cache_resource
def load_stopwords():
    if os.path.exists(STOPWORDS_PATH):
        with open(STOPWORDS_PATH, 'r', encoding='utf-8') as f:
            return {line.strip() for line in f} [cite: 104-105]
    return set()

def load_data():
    return pd.read_csv(DATA_PATH, sep=';', encoding='utf-8-sig') [cite: 169-171]

# Khởi tạo hoặc cập nhật Model trong Session State
if 'model' not in st.session_state:
    df = load_data()
    stop_words = load_stopwords()
    model = BetterNaiveBayes()
    model.train(df, stop_words)
    st.session_state.model = model
    st.session_state.stop_words = stop_words

# --- GIAO DIỆN ---
st.title("🛡️ Spam Detector: Feedback & Active Learning")

msg = st.text_area("Nhập tin nhắn để kiểm tra:", height=150)

if msg:
    score = st.session_state.model.classify(msg, st.session_state.stop_words)
    is_spam = score > 0.8 # Ngưỡng (Threshold) [cite: 51-52]
    
    if is_spam:
        st.error(f"Dự đoán: SPAM ({score*100:.2f}%)")
    else:
        st.success(f"Dự đoán: AN TOÀN ({(1-score)*100:.2f}%)")

    # --- CHỨC NĂNG BÁO CÁO SAI ---
    st.divider()
    st.write("🤖 **Kết quả này có sai không?** Hãy giúp AI học tập:")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Thực tế là tin AN TOÀN"):
            new_row = pd.DataFrame({'labels': ['ham'], 'texts_vi': [msg]})
            new_row.to_csv(DATA_PATH, mode='a', header=False, index=False, sep=';', encoding='utf-8-sig')
            st.success("Đã ghi nhận! Mô hình sẽ được cập nhật.")
            st.cache_resource.clear() # Xóa cache để train lại
            st.rerun()
            
    with col2:
        if st.button("🚩 Thực tế là tin SPAM"):
            new_row = pd.DataFrame({'labels': ['spam'], 'texts_vi': [msg]})
            new_row.to_csv(DATA_PATH, mode='a', header=False, index=False, sep=';', encoding='utf-8-sig')
            st.warning("Đã ghi nhận! Mô hình sẽ được cập nhật.")
            st.cache_resource.clear()
            st.rerun()

with st.sidebar:
    st.header("📊 Thông số hệ thống")
    df_info = load_data()
    st.write(f"- Mẫu huấn luyện: **{len(df_info)}**")
    st.write(f"- Từ vựng (|V|): **{len(st.session_state.model.vocab)}**")
