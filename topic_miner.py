import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import jieba
from collections import Counter, defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import stats

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class TopicMiner:
    def __init__(self, stopwords=None):
        self.stopwords = stopwords or set()
        jieba.initialize()
    
    def clean_text(self, text):
        import re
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
    
    def get_high_freq_keywords(self, df, top_n=50):
        all_words = []
        for text in df['content']:
            words = self.tokenize(text)
            all_words.extend(words)
        
        word_counts = Counter(all_words)
        top_keywords = word_counts.most_common(top_n)
        
        return {
            'keywords': [k for k, v in top_keywords],
            'frequencies': [v for k, v in top_keywords],
            'keyword_freq': dict(top_keywords),
            'total_words': len(all_words),
            'unique_words': len(word_counts)
        }
    
    def extract_tfidf_keywords(self, df, top_n=30):
        processed_texts = []
        for text in df['content']:
            words = self.tokenize(text)
            processed_texts.append(' '.join(words))
        
        if not processed_texts or all(t.strip() == '' for t in processed_texts):
            return {'keywords': [], 'scores': [], 'keyword_score': {}}
        
        try:
            vectorizer = TfidfVectorizer(max_features=1000)
            tfidf_matrix = vectorizer.fit_transform(processed_texts)
            
            feature_names = vectorizer.get_feature_names_out()
            avg_tfidf = np.array(tfidf_matrix.mean(axis=0))[0]
            
            keyword_scores = list(zip(feature_names, avg_tfidf))
            keyword_scores.sort(key=lambda x: x[1], reverse=True)
            
            top_keywords = keyword_scores[:top_n]
            
            return {
                'keywords': [k for k, v in top_keywords],
                'scores': [v for k, v in top_keywords],
                'keyword_score': dict(top_keywords),
                'tfidf_matrix': tfidf_matrix,
                'feature_names': feature_names
            }
        except Exception as e:
            print(f"TF-IDF提取失败: {e}")
            return {'keywords': [], 'scores': [], 'keyword_score': {}}
    
    def analyze_sentiment_keywords(self, df, min_freq=5):
        positive_words = defaultdict(int)
        negative_words = defaultdict(int)
        neutral_words = defaultdict(int)
        
        word_sentiment_scores = defaultdict(list)
        
        for idx, row in df.iterrows():
            text = row['content']
            sentiment_score = row['sentiment_score']
            sentiment_type = row['sentiment_type']
            
            words = self.tokenize(text)
            
            for word in words:
                word_sentiment_scores[word].append(sentiment_score)
                
                if sentiment_type == '积极':
                    positive_words[word] += 1
                elif sentiment_type == '消极':
                    negative_words[word] += 1
                else:
                    neutral_words[word] += 1
        
        word_stats = []
        for word, scores in word_sentiment_scores.items():
            total_count = len(scores)
            if total_count < min_freq:
                continue
            
            avg_score = np.mean(scores)
            std_score = np.std(scores)
            pos_count = positive_words[word]
            neg_count = negative_words[word]
            neu_count = neutral_words[word]
            
            pos_ratio = pos_count / total_count if total_count > 0 else 0
            neg_ratio = neg_count / total_count if total_count > 0 else 0
            neu_ratio = neu_count / total_count if total_count > 0 else 0
            
            sentiment_bias = '中性'
            if pos_ratio > 0.5:
                sentiment_bias = '偏正面'
            elif neg_ratio > 0.3:
                sentiment_bias = '偏负面'
            
            word_stats.append({
                'word': word,
                'total_count': total_count,
                'avg_sentiment': avg_score,
                'std_sentiment': std_score,
                'positive_count': pos_count,
                'negative_count': neg_count,
                'neutral_count': neu_count,
                'positive_ratio': pos_ratio,
                'negative_ratio': neg_ratio,
                'neutral_ratio': neu_ratio,
                'sentiment_bias': sentiment_bias
            })
        
        word_stats_df = pd.DataFrame(word_stats)
        
        if len(word_stats_df) == 0:
            return {
                'positive_keywords': [],
                'negative_keywords': [],
                'neutral_keywords': [],
                'word_stats': pd.DataFrame()
            }
        
        positive_keywords = word_stats_df[
            (word_stats_df['sentiment_bias'] == '偏正面')
        ].sort_values('positive_ratio', ascending=False).head(20)
        
        negative_keywords = word_stats_df[
            (word_stats_df['sentiment_bias'] == '偏负面')
        ].sort_values('negative_ratio', ascending=False).head(20)
        
        neutral_keywords = word_stats_df[
            (word_stats_df['sentiment_bias'] == '中性')
        ].sort_values('total_count', ascending=False).head(20)
        
        return {
            'positive_keywords': positive_keywords.to_dict('records'),
            'negative_keywords': negative_keywords.to_dict('records'),
            'neutral_keywords': neutral_keywords.to_dict('records'),
            'word_stats': word_stats_df
        }
    
    def extract_n_grams(self, df, n=2, top_n=30):
        all_ngrams = []
        
        for text in df['content']:
            words = self.tokenize(text)
            if len(words) >= n:
                for i in range(len(words) - n + 1):
                    ngram = ' '.join(words[i:i+n])
                    all_ngrams.append(ngram)
        
        ngram_counts = Counter(all_ngrams)
        top_ngrams = ngram_counts.most_common(top_n)
        
        return {
            'ngrams': [k for k, v in top_ngrams],
            'frequencies': [v for k, v in top_ngrams],
            'ngram_freq': dict(top_ngrams)
        }


class TopicVisualizer:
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
    
    def plot_keyword_freq(self, keyword_data, filename='keyword_freq.png', top_n=20):
        keywords = keyword_data['keywords'][:top_n]
        frequencies = keyword_data['frequencies'][:top_n]
        
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(keywords)), frequencies, color='#3498db', alpha=0.7)
        plt.yticks(range(len(keywords)), keywords)
        plt.xlabel('词频')
        plt.ylabel('关键词')
        plt.title(f'高频关键词Top{top_n}')
        plt.gca().invert_yaxis()
        
        for i, v in enumerate(frequencies):
            plt.text(v + max(frequencies) * 0.01, i, str(v), va='center')
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_tfidf_keywords(self, tfidf_data, filename='tfidf_keywords.png', top_n=20):
        if not tfidf_data['keywords']:
            plt.figure(figsize=(10, 6))
            plt.text(0.5, 0.5, '暂无TF-IDF关键词数据', ha='center', va='center', fontsize=14)
            plt.axis('off')
            return self.save_figure(filename)
        
        keywords = tfidf_data['keywords'][:top_n]
        scores = tfidf_data['scores'][:top_n]
        
        plt.figure(figsize=(12, 8))
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(keywords)))
        bars = plt.barh(range(len(keywords)), scores, color=colors, alpha=0.8)
        plt.yticks(range(len(keywords)), keywords)
        plt.xlabel('TF-IDF得分')
        plt.ylabel('关键词')
        plt.title(f'TF-IDF核心关键词Top{top_n}')
        plt.gca().invert_yaxis()
        
        for i, v in enumerate(scores):
            plt.text(v + max(scores) * 0.01, i, f'{v:.4f}', va='center')
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_sentiment_keywords(self, sentiment_keyword_data, filename='sentiment_keywords.png'):
        pos_keywords = sentiment_keyword_data['positive_keywords'][:10]
        neg_keywords = sentiment_keyword_data['negative_keywords'][:10]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        ax1 = axes[0, 0]
        if pos_keywords:
            words = [k['word'] for k in pos_keywords]
            ratios = [k['positive_ratio'] for k in pos_keywords]
            colors = plt.cm.Greens(np.linspace(0.4, 0.8, len(words)))
            bars = ax1.barh(range(len(words)), ratios, color=colors, alpha=0.8)
            ax1.set_yticks(range(len(words)))
            ax1.set_yticklabels(words)
            ax1.set_xlabel('正面关联比例')
            ax1.set_title('偏正面关键词Top10')
            ax1.invert_yaxis()
            ax1.set_xlim([0, 1])
            
            for i, v in enumerate(ratios):
                ax1.text(v + 0.01, i, f'{v:.1%}', va='center')
        
        ax2 = axes[0, 1]
        if neg_keywords:
            words = [k['word'] for k in neg_keywords]
            ratios = [k['negative_ratio'] for k in neg_keywords]
            colors = plt.cm.Reds(np.linspace(0.4, 0.8, len(words)))
            bars = ax2.barh(range(len(words)), ratios, color=colors, alpha=0.8)
            ax2.set_yticks(range(len(words)))
            ax2.set_yticklabels(words)
            ax2.set_xlabel('负面关联比例')
            ax2.set_title('偏负面关键词Top10')
            ax2.invert_yaxis()
            ax2.set_xlim([0, 1])
            
            for i, v in enumerate(ratios):
                ax2.text(v + 0.01, i, f'{v:.1%}', va='center')
        
        ax3 = axes[1, 0]
        if pos_keywords:
            words = [k['word'] for k in pos_keywords]
            avg_scores = [k['avg_sentiment'] for k in pos_keywords]
            colors = ['#2ecc71' if s > 0.65 else '#f39c12' if s >= 0.4 else '#e74c3c' for s in avg_scores]
            bars = ax3.bar(range(len(words)), avg_scores, color=colors, alpha=0.7)
            ax3.set_xticks(range(len(words)))
            ax3.set_xticklabels(words, rotation=45, ha='right')
            ax3.set_ylabel('平均情感得分')
            ax3.set_title('正面关键词平均情感得分')
            ax3.set_ylim([0, 1])
            ax3.axhline(y=0.65, color='#2ecc71', linestyle='--', alpha=0.7)
            ax3.axhline(y=0.4, color='#f39c12', linestyle='--', alpha=0.7)
        
        ax4 = axes[1, 1]
        if neg_keywords:
            words = [k['word'] for k in neg_keywords]
            avg_scores = [k['avg_sentiment'] for k in neg_keywords]
            colors = ['#2ecc71' if s > 0.65 else '#f39c12' if s >= 0.4 else '#e74c3c' for s in avg_scores]
            bars = ax4.bar(range(len(words)), avg_scores, color=colors, alpha=0.7)
            ax4.set_xticks(range(len(words)))
            ax4.set_xticklabels(words, rotation=45, ha='right')
            ax4.set_ylabel('平均情感得分')
            ax4.set_title('负面关键词平均情感得分')
            ax4.set_ylim([0, 1])
            ax4.axhline(y=0.65, color='#2ecc71', linestyle='--', alpha=0.7)
            ax4.axhline(y=0.4, color='#f39c12', linestyle='--', alpha=0.7)
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_ngrams(self, ngram_data, filename='ngrams.png', top_n=15):
        ngrams = ngram_data['ngrams'][:top_n]
        frequencies = ngram_data['frequencies'][:top_n]
        
        plt.figure(figsize=(12, 8))
        colors = plt.cm.Purples(np.linspace(0.4, 0.8, len(ngrams)))
        bars = plt.barh(range(len(ngrams)), frequencies, color=colors, alpha=0.8)
        plt.yticks(range(len(ngrams)), ngrams)
        plt.xlabel('词频')
        plt.ylabel('二元词组')
        plt.title(f'高频二元词组Top{top_n}')
        plt.gca().invert_yaxis()
        
        for i, v in enumerate(frequencies):
            plt.text(v + max(frequencies) * 0.01, i, str(v), va='center')
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_keyword_comparison(self, high_freq_data, tfidf_data, filename='keyword_comparison.png'):
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        ax1 = axes[0]
        high_freq_top10 = high_freq_data['keywords'][:10]
        high_freq_counts = high_freq_data['frequencies'][:10]
        colors = plt.cm.Blues(np.linspace(0.4, 0.8, len(high_freq_top10)))
        bars = ax1.bar(high_freq_top10, high_freq_counts, color=colors, alpha=0.7)
        ax1.set_xlabel('关键词')
        ax1.set_ylabel('词频')
        ax1.set_title('高频关键词（词频统计）')
        ax1.tick_params(axis='x', rotation=45)
        
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + max(high_freq_counts) * 0.01,
                    f'{int(height)}', ha='center', va='bottom')
        
        ax2 = axes[1]
        if tfidf_data['keywords']:
            tfidf_top10 = tfidf_data['keywords'][:10]
            tfidf_scores = tfidf_data['scores'][:10]
            colors = plt.cm.Greens(np.linspace(0.4, 0.8, len(tfidf_top10)))
            bars = ax2.bar(tfidf_top10, tfidf_scores, color=colors, alpha=0.7)
            ax2.set_xlabel('关键词')
            ax2.set_ylabel('TF-IDF得分')
            ax2.set_title('核心关键词（TF-IDF）')
            ax2.tick_params(axis='x', rotation=45)
            
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + max(tfidf_scores) * 0.01,
                        f'{height:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        return self.save_figure(filename)
