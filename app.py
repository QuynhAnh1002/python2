import streamlit as st
import pandas as pd
import re
import math
import os
from collections import defaultdict
from underthesea import word_tokenize

# --- CẤU HÌNH ---
DATA_PATH = 'datavn.csv'
STOPWORDS_PATH = 'vietnamese-stopwords.txt'

# --- TIỀN XỬ LÝ ---
def clean_tokenize(text, stop_words):
    text = str(text).lower() [cite: 106-107]
    tokens = word_tokenize(text, format="chose") [cite: 106-108]
    words = [w for w in tokens if re.match(r'^\w+$', w) and w not in stop_words] [cite: 98, 104-105]
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words)-1)]
    return words + bigrams

class BetterNaiveBayes:
    def __init__(self, k=1.0):
        self.k = k
        self.vocab = set()
        self.word_counts = {'spam': defaultdict(int), 'ham': defaultdict(int)}
        self.class_counts = {'spam': 0, 'ham': 0}

    def train(self, df, stop_words):
        # Reset lại để train mới hoàn toàn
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
        
        log_p_s = math.log(self.class_counts['spam'] / total) [cite: 33-36]
        log_p_h = math.log(self.class_counts['ham'] / total) [cite: 33-36]

        n_s = sum(self.word_counts['spam'].values())
        n_h = sum(self.word_counts['ham'].values())
        v_size = len(self.vocab)

        for token in tokens:
            if token in self.vocab:
                log_p_s += math.log((self.word_counts['spam'][token] + self.k) / (n_s + self.k * v_size)) [cite: 56-62]
                log_p_h += math.log((self.word_counts['ham'][token] + self.k) / (n_h + self.k * v_size)) [cite: 56-62]

        max_log = max(log_p_s, log_p_h)
        prob_spam = math.exp(log_p_s - max_log)
        prob_ham = math.exp(log_p_h - max_log)
        return prob_spam / (prob_spam + prob_ham)

# --- QUẢN LÝ DỮ LIỆU & HUẤN LUYỆN ---
def load_data():
    stop_words = set()
    if os.path.exists(STOPWORDS_PATH):
        with open(STOPWORDS_PATH, 'r', encoding='utf-8') as f:
            stop_words = {line.strip() for line in f} [cite: 104-105]
    df = pd.read_csv(DATA_PATH, sep=';', encoding='utf-8-sig') [cite: 169-171]
    return df, stop_words

# Sử dụng Session State để lưu model trong phiên làm việc
if 'model' not in st.session_state:
    df, stop_words = load_data()
    model = BetterNaiveBayes()
    model.train(df, stop_words)
    st.session_state.model = model
    st.session_state.stop_words = stop_words

# --- GIAO DIỆN ---
st.title("🛡️ Spam Detector: Feedback & Learning")

msg = st.text_area("Nhập tin nhắn để kiểm tra:", height=150)

if msg:
    score = st.session_state.model.classify(msg, st.session_state.stop_words)
    is_spam = score > 0.8
    
    if is_spam:
        st.error(f"Dự đoán: SPAM ({score*100:.2f}%)")
    else:
        st.success(f"Dự đoán: AN TOÀN ({(1-score)*100:.2f}%)")

    # --- CHỨC NĂNG PHẢN HỒI ---
    st.divider()
    st.write("🤖 **Kết quả này có sai không?** Hãy giúp AI học tập:")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Báo cáo đây là tin AN TOÀN"):
            new_data = pd.DataFrame({'labels': ['ham'], 'texts_vi': [msg]})
            new_data.to_csv(DATA_PATH, mode='a', header=False, index=False, sep=';', encoding='utf-8-sig')
            st.rerun() # Tải lại để train lại model với data mới
            
    with col2:
        if st.button("Báo cáo đây là tin SPAM"):
            new_data = pd.DataFrame({'labels': ['spam'], 'texts_vi': [msg]})
            new_data.to_csv(DATA_PATH, mode='a', header=False, index=False, sep=';', encoding='utf-8-sig')
            st.rerun()

# Sidebar hiển thị trạng thái hiện tại
with st.sidebar:
    df_current, _ = load_data()
    st.write(f"Tổng mẫu trong Database: **{len(df_current)}**")
    if st.button("Làm mới mô hình (Train lại)"):
        st.session_state.model.train(df_current, st.session_state.stop_words)
        st.toast("Đã huấn luyện lại mô hình!")
