import pandas as pd
import numpy as np
import jieba
from collections import Counter, defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

class MusicRecommender:
    def __init__(self, stopwords=None):
        self.stopwords = stopwords or set()
        self.song_database = {}
        self.song_keywords = {}
        self.song_sentiments = {}
        self.vectorizer = None
        self.tfidf_matrix = None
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
    
    def add_song(self, song_id, song_name, comments_df, song_info=None):
        all_words = []
        for text in comments_df['content']:
            words = self.tokenize(text)
            all_words.extend(words)
        
        word_freq = Counter(all_words)
        top_keywords = word_freq.most_common(30)
        
        avg_sentiment = comments_df['sentiment_score'].mean()
        sentiment_counts = comments_df['sentiment_type'].value_counts().to_dict()
        
        processed_comments = [' '.join(self.tokenize(text)) for text in comments_df['content']]
        
        self.song_database[song_id] = {
            'song_name': song_name,
            'comments_df': comments_df,
            'processed_comments': processed_comments,
            'song_info': song_info or {}
        }
        
        self.song_keywords[song_id] = {
            'keywords': [k for k, v in top_keywords],
            'frequencies': [v for k, v in top_keywords],
            'word_freq': dict(word_freq)
        }
        
        self.song_sentiments[song_id] = {
            'avg_sentiment': avg_sentiment,
            'sentiment_counts': sentiment_counts,
            'sentiment_type': self._classify_overall_sentiment(avg_sentiment)
        }
    
    def _classify_overall_sentiment(self, avg_score):
        if avg_score > 0.65:
            return '积极'
        elif avg_score >= 0.4:
            return '中性'
        else:
            return '消极'
    
    def build_tfidf_model(self):
        if not self.song_database:
            return False
        
        all_processed = []
        self.song_ids_list = []
        
        for song_id, data in self.song_database.items():
            combined_text = ' '.join(data['processed_comments'])
            all_processed.append(combined_text)
            self.song_ids_list.append(song_id)
        
        if not all_processed or all(t.strip() == '' for t in all_processed):
            return False
        
        try:
            self.vectorizer = TfidfVectorizer(max_features=5000)
            self.tfidf_matrix = self.vectorizer.fit_transform(all_processed)
            return True
        except:
            return False
    
    def calculate_similarity(self, song_id1, song_id2):
        if song_id1 not in self.song_database or song_id2 not in self.song_database:
            return 0
        
        keywords1 = set(self.song_keywords[song_id1]['keywords'][:20])
        keywords2 = set(self.song_keywords[song_id2]['keywords'][:20])
        
        if not keywords1 or not keywords2:
            keyword_sim = 0
        else:
            keyword_sim = len(keywords1 & keywords2) / len(keywords1 | keywords2)
        
        sentiment1 = self.song_sentiments[song_id1]['avg_sentiment']
        sentiment2 = self.song_sentiments[song_id2]['avg_sentiment']
        sentiment_sim = 1 - abs(sentiment1 - sentiment2)
        
        tfidf_sim = 0
        if self.tfidf_matrix is not None and song_id1 in self.song_ids_list and song_id2 in self.song_ids_list:
            idx1 = self.song_ids_list.index(song_id1)
            idx2 = self.song_ids_list.index(song_id2)
            tfidf_sim = cosine_similarity(
                self.tfidf_matrix[idx1:idx1+1], 
                self.tfidf_matrix[idx2:idx2+1]
            )[0][0]
        
        overall_sim = (keyword_sim * 0.3 + sentiment_sim * 0.3 + tfidf_sim * 0.4)
        
        return {
            'keyword_similarity': keyword_sim,
            'sentiment_similarity': sentiment_sim,
            'tfidf_similarity': tfidf_sim,
            'overall_similarity': overall_sim
        }
    
    def recommend_by_similarity(self, target_song_id, top_n=5, sentiment_weight='same'):
        if target_song_id not in self.song_database:
            return []
        
        target_sentiment = self.song_sentiments[target_song_id]['avg_sentiment']
        target_type = self.song_sentiments[target_song_id]['sentiment_type']
        
        recommendations = []
        
        for song_id in self.song_database:
            if song_id == target_song_id:
                continue
            
            similarity = self.calculate_similarity(target_song_id, song_id)
            
            if sentiment_weight == 'same':
                adjusted_score = similarity['overall_similarity'] * similarity['sentiment_similarity']
            elif sentiment_weight == 'opposite':
                adjusted_score = similarity['overall_similarity'] * (1 - similarity['sentiment_similarity'])
            else:
                adjusted_score = similarity['overall_similarity']
            
            recommendations.append({
                'song_id': song_id,
                'song_name': self.song_database[song_id]['song_name'],
                'similarity': similarity,
                'adjusted_score': adjusted_score,
                'target_sentiment': target_type,
                'recommended_sentiment': self.song_sentiments[song_id]['sentiment_type'],
                'keywords': self.song_keywords[song_id]['keywords'][:10]
            })
        
        recommendations.sort(key=lambda x: x['adjusted_score'], reverse=True)
        
        return recommendations[:top_n]
    
    def recommend_by_sentiment_range(self, min_sentiment=0.0, max_sentiment=1.0, top_n=5):
        matching_songs = []
        
        for song_id in self.song_database:
            song_sentiment = self.song_sentiments[song_id]['avg_sentiment']
            if min_sentiment <= song_sentiment <= max_sentiment:
                matching_songs.append({
                    'song_id': song_id,
                    'song_name': self.song_database[song_id]['song_name'],
                    'avg_sentiment': song_sentiment,
                    'sentiment_type': self.song_sentiments[song_id]['sentiment_type'],
                    'keywords': self.song_keywords[song_id]['keywords'][:10],
                    'comment_count': len(self.song_database[song_id]['comments_df'])
                })
        
        matching_songs.sort(key=lambda x: x['avg_sentiment'], 
                           reverse=True if max_sentiment > 0.5 else False)
        
        return matching_songs[:top_n]
    
    def recommend_by_keywords(self, keywords, top_n=5):
        if not keywords:
            return []
        
        keyword_set = set([k.lower() for k in keywords])
        
        matching_songs = []
        
        for song_id in self.song_database:
            song_keywords = set([k.lower() for k in self.song_keywords[song_id]['keywords'][:20]])
            
            overlap = len(keyword_set & song_keywords)
            if overlap > 0:
                keyword_freq = self.song_keywords[song_id]['word_freq']
                match_score = sum([keyword_freq.get(k, 0) for k in keyword_set])
                
                matching_songs.append({
                    'song_id': song_id,
                    'song_name': self.song_database[song_id]['song_name'],
                    'match_score': match_score,
                    'matching_keywords': list(keyword_set & song_keywords),
                    'avg_sentiment': self.song_sentiments[song_id]['avg_sentiment'],
                    'sentiment_type': self.song_sentiments[song_id]['sentiment_type'],
                    'all_keywords': self.song_keywords[song_id]['keywords'][:10]
                })
        
        matching_songs.sort(key=lambda x: x['match_score'], reverse=True)
        
        return matching_songs[:top_n]
    
    def get_song_summary(self, song_id):
        if song_id not in self.song_database:
            return None
        
        return {
            'song_id': song_id,
            'song_name': self.song_database[song_id]['song_name'],
            'sentiment': self.song_sentiments[song_id],
            'keywords': self.song_keywords[song_id]['keywords'][:15],
            'comment_count': len(self.song_database[song_id]['comments_df']),
            'song_info': self.song_database[song_id]['song_info']
        }
    
    def get_all_songs(self):
        songs = []
        for song_id in self.song_database:
            songs.append(self.get_song_summary(song_id))
        return songs


class SimpleRecommender:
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
    
    def analyze_song_profile(self, df):
        all_words = []
        for text in df['content']:
            words = self.tokenize(text)
            all_words.extend(words)
        
        word_freq = Counter(all_words)
        top_keywords = word_freq.most_common(30)
        
        avg_sentiment = df['sentiment_score'].mean()
        sentiment_counts = df['sentiment_type'].value_counts().to_dict()
        
        profile = {
            'avg_sentiment': avg_sentiment,
            'sentiment_type': self._classify_sentiment(avg_sentiment),
            'sentiment_counts': sentiment_counts,
            'keywords': [k for k, v in top_keywords],
            'keyword_freq': dict(top_keywords),
            'total_comments': len(df),
            'avg_comment_length': df['comment_length'].mean()
        }
        
        return profile
    
    def _classify_sentiment(self, score):
        if score > 0.65:
            return '积极'
        elif score >= 0.4:
            return '中性'
        else:
            return '消极'
    
    def generate_demo_recommendations(self, current_profile, recommendation_type='similar'):
        demo_songs = [
            {
                'song_name': '类似情感的歌曲A',
                'sentiment_type': '积极' if current_profile['sentiment_type'] == '积极' else '消极',
                'avg_sentiment': current_profile['avg_sentiment'] + np.random.uniform(-0.1, 0.1),
                'keywords': current_profile['keywords'][:5] + ['推荐词1', '推荐词2'],
                'similarity_score': 0.85 + np.random.uniform(0, 0.1),
                'reason': '情感倾向相似，关键词匹配度高'
            },
            {
                'song_name': '相同主题的歌曲B',
                'sentiment_type': current_profile['sentiment_type'],
                'avg_sentiment': current_profile['avg_sentiment'] + np.random.uniform(-0.15, 0.15),
                'keywords': current_profile['keywords'][:3] + ['主题词1', '主题词2', '主题词3'],
                'similarity_score': 0.78 + np.random.uniform(0, 0.1),
                'reason': '讨论主题相近，评论内容相似度高'
            },
            {
                'song_name': '高热度相关歌曲C',
                'sentiment_type': '中性',
                'avg_sentiment': 0.55 + np.random.uniform(-0.1, 0.1),
                'keywords': current_profile['keywords'][:4] + ['热词1', '热词2'],
                'similarity_score': 0.72 + np.random.uniform(0, 0.1),
                'reason': '高热度歌曲，与当前歌曲有部分关键词重叠'
            }
        ]
        
        if recommendation_type == 'opposite':
            for song in demo_songs:
                song['sentiment_type'] = '消极' if current_profile['sentiment_type'] == '积极' else '积极'
                song['avg_sentiment'] = 1 - current_profile['avg_sentiment'] + np.random.uniform(-0.1, 0.1)
                song['reason'] = '情感对比强烈，可能带来不同感受'
        
        demo_songs.sort(key=lambda x: x['similarity_score'], reverse=True)
        
        return demo_songs
    
    def analyze_recommendation_fit(self, current_profile, recommended_song):
        current_keywords = set(current_profile['keywords'][:15])
        recommended_keywords = set(recommended_song.get('keywords', []))
        
        keyword_overlap = len(current_keywords & recommended_keywords) / max(len(current_keywords | recommended_keywords), 1)
        
        sentiment_diff = abs(current_profile['avg_sentiment'] - recommended_song.get('avg_sentiment', 0.5))
        
        fit_analysis = {
            'keyword_overlap_ratio': keyword_overlap,
            'sentiment_difference': sentiment_diff,
            'sentiment_match': current_profile['sentiment_type'] == recommended_song.get('sentiment_type', '中性'),
            'overall_fit': '很好' if (keyword_overlap > 0.3 and sentiment_diff < 0.3) else 
                          '一般' if (keyword_overlap > 0.1 or sentiment_diff < 0.5) else '较低'
        }
        
        return fit_analysis
