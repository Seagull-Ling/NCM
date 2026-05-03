import pandas as pd
import numpy as np
import jieba
import re
from snownlp import SnowNLP
from collections import Counter
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class DataLoader:
    def __init__(self):
        self.stopwords = self._load_stopwords()
    
    def _load_stopwords(self):
        stopwords = set()
        default_stopwords = {
            '的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
            '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好',
            '自己', '这', '那', '她', '他', '它', '们', '这个', '那个', '什么', '怎么',
            '为什么', '哪', '哪里', '谁', '多少', '几', '啊', '吧', '呢', '吗', '呀', '哦',
            '嗯', '哈', '啦', '呀', '嘛', '哟', '么', '哒', '吖', '呗', '噻', '咩', '嗷'
        }
        return default_stopwords
    
    def load_comments(self, file_path):
        if file_path.endswith('.csv'):
            return self._load_csv(file_path)
        elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            return self._load_excel(file_path)
        elif file_path.endswith('.txt'):
            return self._load_txt(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {file_path}")
    
    def _load_csv(self, file_path):
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
        except:
            try:
                df = pd.read_csv(file_path, encoding='gbk')
            except:
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                comments = []
                for line in lines:
                    line = line.strip()
                    if line and len(line) > 1:
                        comments.append({
                            'content': line,
                            'userId': None,
                            'nickname': None,
                            'likedCount': 0,
                            'time': None
                        })
                return pd.DataFrame(comments)
        
        if 'content' not in df.columns:
            if len(df.columns) >= 1:
                df['content'] = df.iloc[:, 0].astype(str)
            else:
                raise ValueError("CSV文件中未找到评论内容列")
        
        return self._standardize_dataframe(df)
    
    def _load_excel(self, file_path):
        df = pd.read_excel(file_path)
        return self._standardize_dataframe(df)
    
    def _load_txt(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        comments = []
        for i, line in enumerate(lines):
            line = line.strip()
            if line and len(line) > 1:
                comments.append({
                    'content': line,
                    'userId': None,
                    'nickname': None,
                    'likedCount': 0,
                    'time': None,
                    'index': i
                })
        
        return pd.DataFrame(comments)
    
    def _standardize_dataframe(self, df):
        column_mapping = {
            'content': 'content',
            '评论内容': 'content',
            '评论': 'content',
            'text': 'content',
            'userId': 'userId',
            '用户Id': 'userId',
            'nickname': 'nickname',
            '昵称': 'nickname',
            'likedCount': 'likedCount',
            '点赞数': 'likedCount',
            'time': 'time',
            '评论时间': 'time',
            '评论长度': 'comment_length'
        }
        
        new_df = pd.DataFrame()
        for old_col, new_col in column_mapping.items():
            if old_col in df.columns:
                new_df[new_col] = df[old_col]
        
        if 'content' not in new_df.columns:
            if len(df.columns) >= 1:
                new_df['content'] = df.iloc[:, 0].astype(str)
            else:
                raise ValueError("无法识别评论内容列")
        
        for col in ['userId', 'nickname', 'time']:
            if col not in new_df.columns:
                new_df[col] = None
        
        if 'likedCount' not in new_df.columns:
            new_df['likedCount'] = 0
        
        new_df['content'] = new_df['content'].astype(str)
        new_df['comment_length'] = new_df['content'].str.len()
        
        return new_df


class SentimentAnalyzer:
    def __init__(self):
        pass
    
    def analyze_sentiment(self, text):
        try:
            s = SnowNLP(text)
            score = s.sentiments
            return score
        except:
            return 0.5
    
    def classify_sentiment(self, score):
        if score > 0.65:
            return '积极'
        elif score >= 0.4 and score <= 0.65:
            return '中性'
        else:
            return '消极'
    
    def analyze_dataframe(self, df):
        df = df.copy()
        df['sentiment_score'] = df['content'].apply(self.analyze_sentiment)
        df['sentiment_type'] = df['sentiment_score'].apply(self.classify_sentiment)
        return df


class TextProcessor:
    def __init__(self, stopwords=None):
        self.stopwords = stopwords or set()
    
    def clean_text(self, text):
        text = str(text)
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+#', '', text)
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', '', text)
        return text.strip()
    
    def tokenize(self, text):
        text = self.clean_text(text)
        words = jieba.cut(text)
        words = [w for w in words if w not in self.stopwords and len(w) > 1]
        return words
    
    def get_word_frequencies(self, texts, top_n=50):
        all_words = []
        for text in texts:
            words = self.tokenize(text)
            all_words.extend(words)
        
        word_counts = Counter(all_words)
        return word_counts.most_common(top_n)
    
    def extract_keywords_tfidf(self, texts, top_n=20):
        processed_texts = []
        for text in texts:
            words = self.tokenize(text)
            processed_texts.append(' '.join(words))
        
        if not processed_texts or all(t.strip() == '' for t in processed_texts):
            return []
        
        try:
            vectorizer = TfidfVectorizer(max_features=1000)
            tfidf_matrix = vectorizer.fit_transform(processed_texts)
            
            feature_names = vectorizer.get_feature_names_out()
            avg_tfidf = np.array(tfidf_matrix.mean(axis=0))[0]
            
            keyword_scores = list(zip(feature_names, avg_tfidf))
            keyword_scores.sort(key=lambda x: x[1], reverse=True)
            
            return keyword_scores[:top_n]
        except:
            return []


class Visualizer:
    def __init__(self, output_dir='static'):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
    
    def save_figure(self, filename):
        filepath = os.path.join(self.output_dir, filename)
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        return filepath
    
    def plot_sentiment_distribution(self, df, filename='sentiment_distribution.png'):
        sentiment_counts = df['sentiment_type'].value_counts()
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1 = axes[0]
        colors = {'积极': '#2ecc71', '中性': '#f39c12', '消极': '#e74c3c'}
        color_list = [colors.get(t, '#95a5a6') for t in sentiment_counts.index]
        ax1.bar(sentiment_counts.index, sentiment_counts.values, color=color_list, alpha=0.7)
        ax1.set_xlabel('情感类型')
        ax1.set_ylabel('评论数量')
        ax1.set_title('情感分布柱状图')
        for i, v in enumerate(sentiment_counts.values):
            ax1.text(i, v + 5, str(v), ha='center')
        
        ax2 = axes[1]
        ax2.pie(sentiment_counts.values, labels=sentiment_counts.index, 
                colors=color_list, autopct='%1.1f%%', startangle=90)
        ax2.set_title('情感分布饼图')
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_score_distribution(self, df, filename='score_distribution.png'):
        plt.figure(figsize=(10, 6))
        plt.hist(df['sentiment_score'], bins=np.arange(0, 1.01, 0.05), 
                 facecolor='#3498db', alpha=0.7, edgecolor='white')
        plt.xlabel('情感得分')
        plt.ylabel('评论数量')
        plt.title('情感得分分布直方图')
        plt.grid(axis='y', alpha=0.3)
        return self.save_figure(filename)
    
    def plot_wordcloud(self, word_freq, filename='wordcloud.png'):
        try:
            from wordcloud import WordCloud
            
            word_dict = dict(word_freq)
            
            plt.figure(figsize=(12, 8))
            wc = WordCloud(
                font_path='C:/Windows/Fonts/simhei.ttf',
                background_color='white',
                width=1200,
                height=800,
                max_words=100,
                max_font_size=150
            ).generate_from_frequencies(word_dict)
            
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            plt.title('词云图')
            return self.save_figure(filename)
        except Exception as e:
            print(f"词云生成失败: {e}")
            return self._plot_word_bar(word_freq, filename)
    
    def _plot_word_bar(self, word_freq, filename='word_freq.png'):
        words = [w for w, c in word_freq[:20]]
        counts = [c for w, c in word_freq[:20]]
        
        plt.figure(figsize=(12, 6))
        bars = plt.barh(range(len(words)), counts, color='#3498db', alpha=0.7)
        plt.yticks(range(len(words)), words)
        plt.xlabel('词频')
        plt.ylabel('关键词')
        plt.title('高频关键词Top20')
        plt.gca().invert_yaxis()
        
        for i, v in enumerate(counts):
            plt.text(v + 0.5, i, str(v), va='center')
        
        return self.save_figure(filename)
