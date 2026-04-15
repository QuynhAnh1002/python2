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

st.set_page_config(page_title="VN Spam Detector Pro", layout="wide")

# --- TIỀN XỬ LÝ ---
def clean_tokenize(text, stop_words):
    text = str(text).lower()
    # Tách từ ghép tiếng Việt
    tokens = word_tokenize(text, format="chose")
    # Lọc nhiễu và từ dừng
    words = [w for w in tokens if re.match(r'^\w+$', w) and w not in stop_words]
    # Kỹ thuật Bigrams: Ghép cặp 2 từ liên tiếp
    bigrams = [f"{words[i]}_{words[i+1]}" for i in range(len(words)-1)]
    return words + bigrams

class BetterNaiveBayes:
    def __init__(self, k=1.0):
        self.k = k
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
        
        log_p_s = math.log(self.class_counts['spam'] / total)
        log_p_h = math.log(self.class_counts['ham'] / total)

        n_s = sum(self.word_counts['spam'].values())
        n_h = sum(self.word_counts['ham'].values())
        v_size = len(self.vocab)

        for token in tokens:
            if token in self.vocab:
                log_p_s += math.log((self.word_counts['spam'][token] + self.k) / (n_s + self.k * v_size))
                log_p_h += math.log((self.word_counts['ham'][token] + self.k) / (n_h + self.k * v_size))

        max_log = max(log_p_s, log_p_h)
        prob_spam = math.exp(log_p_s - max_log)
        prob_ham = math.exp(log_p_h - max_log)
        return prob_spam / (prob_spam + prob_ham)

# --- QUẢN LÝ DỮ LIỆU ---
@st.cache_resource
def load_resources():
    stop_words = set()
    if os.path.exists(STOPWORDS_PATH):
        with open(STOPWORDS_PATH, 'r', encoding='utf-8') as f:
            stop_words = {line.strip() for line in f}
    
    df = pd.read_csv(DATA_PATH, sep=';', encoding='utf-8-sig')
    model = BetterNaiveBayes()
    model.train(df, stop_words)
    return model, stop_words, df

model, stop_words, df_train = load_resources()

# --- GIAO DIỆN CHÍNH ---
st.title("🛡️ Phân tích & Phát hiện Tin nhắn Rác")

with st.sidebar:
    st.header("📊 Thông số Model")
    st.write(f"- Mẫu huấn luyện: **{len(df_train)}**")
    st.write(f"- Từ vựng (|V|): **{len(model.vocab)}**")
    st.info("Độ chính xác tham chiếu (NB): **81.23%**")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📝 Kiểm tra tin nhắn")
    msg = st.text_area("Nhập nội dung:", height=150, placeholder="Ví dụ: Chúc mừng bạn đã trúng thưởng...")
    run_btn = st.button("🚀 Phân tích ngay")

if msg:
    score = model.classify(msg, stop_words)
    
    with col2:
        st.subheader("📈 Kết quả phân tích")
        if score > 0.8:
            st.error(f"### KẾT QUẢ: SPAM ({score*100:.2f}%)")
        else:
            st.success(f"### KẾT QUẢ: AN TOÀN ({(1-score)*100:.2f}%)")

        # Trực quan hóa
        tokens = set(clean_tokenize(msg, stop_words))
        impact_data = []
        n_s, n_h, v_size = sum(model.word_counts['spam'].values()), sum(model.word_counts['ham'].values()), len(model.vocab)

        for t in tokens:
            if t in model.vocab:
                p_s = (model.word_counts['spam'][t] + model.k) / (n_s + model.k * v_size)
                p_h = (model.word_counts['ham'][t] + model.k) / (n_h + model.k * v_size)
                impact_data.append({"Từ khóa": t, "Trọng số Spam": p_s / p_h})
        
        if impact_data:
            df_impact = pd.DataFrame(impact_data).sort_values(by="Trọng số Spam", ascending=False).head(10)
            st.bar_chart(df_impact.set_index("Từ khóa"))

    # --- CHỨC NĂNG BÁO CÁO SAI ---
    st.divider()
    st.write("🤖 **AI dự đoán sai?** Hãy giúp mô hình học tập:")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("✅ Thực tế là AN TOÀN"):
            new_row = pd.DataFrame({'labels': ['ham'], 'texts_vi': [msg]})
            new_row.to_csv(DATA_PATH, mode='a', header=False, index=False, sep=';', encoding='utf-8-sig')
            st.cache_resource.clear()
            st.rerun()
    with c2:
        if st.button("🚩 Thực tế là SPAM"):
            new_row = pd.DataFrame({'labels': ['spam'], 'texts_vi': [msg]})
            new_row.to_csv(DATA_PATH, mode='a', header=False, index=False, sep=';', encoding='utf-8-sig')
            st.cache_resource.clear()
            st.rerun()
