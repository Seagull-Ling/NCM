import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from collections import Counter, defaultdict
from scipy import stats

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class UserProfiler:
    def __init__(self):
        pass
    
    def aggregate_user_stats(self, df):
        if 'userId' not in df.columns or df['userId'].isna().all():
            return self._aggregate_by_sequence(df)
        
        user_stats = df.groupby('userId').agg({
            'content': 'count',
            'comment_length': ['mean', 'sum'],
            'sentiment_score': ['mean', 'std', 'min', 'max'],
            'likedCount': 'sum',
            'nickname': 'first'
        }).reset_index()
        
        user_stats.columns = ['userId', 'comment_count', 'avg_comment_length', 
                              'total_comment_length', 'avg_sentiment', 'std_sentiment',
                              'min_sentiment', 'max_sentiment', 'total_likes', 'nickname']
        
        user_stats['sentiment_consistency'] = 1 - user_stats['std_sentiment'].fillna(0.5)
        
        positive_ratio = df[df['sentiment_type'] == '积极'].groupby('userId').size()
        negative_ratio = df[df['sentiment_type'] == '消极'].groupby('userId').size()
        neutral_ratio = df[df['sentiment_type'] == '中性'].groupby('userId').size()
        
        user_stats = user_stats.merge(
            pd.DataFrame({'positive_count': positive_ratio}), 
            on='userId', how='left'
        ).merge(
            pd.DataFrame({'negative_count': negative_ratio}), 
            on='userId', how='left'
        ).merge(
            pd.DataFrame({'neutral_count': neutral_ratio}), 
            on='userId', how='left'
        )
        
        user_stats['positive_count'] = user_stats['positive_count'].fillna(0)
        user_stats['negative_count'] = user_stats['negative_count'].fillna(0)
        user_stats['neutral_count'] = user_stats['neutral_count'].fillna(0)
        
        user_stats['positive_ratio'] = user_stats['positive_count'] / user_stats['comment_count']
        user_stats['negative_ratio'] = user_stats['negative_count'] / user_stats['comment_count']
        user_stats['neutral_ratio'] = user_stats['neutral_count'] / user_stats['comment_count']
        
        user_stats['dominant_sentiment'] = user_stats[['positive_ratio', 'negative_ratio', 'neutral_ratio']].idxmax(axis=1)
        user_stats['dominant_sentiment'] = user_stats['dominant_sentiment'].replace({
            'positive_ratio': '积极',
            'negative_ratio': '消极', 
            'neutral_ratio': '中性'
        })
        
        return user_stats
    
    def _aggregate_by_sequence(self, df):
        df = df.copy()
        df['virtual_user'] = (df.index / 5).astype(int)
        
        user_stats = df.groupby('virtual_user').agg({
            'content': 'count',
            'comment_length': ['mean', 'sum'],
            'sentiment_score': ['mean', 'std', 'min', 'max'],
            'likedCount': 'sum'
        }).reset_index()
        
        user_stats.columns = ['userId', 'comment_count', 'avg_comment_length', 
                              'total_comment_length', 'avg_sentiment', 'std_sentiment',
                              'min_sentiment', 'max_sentiment', 'total_likes']
        
        user_stats['sentiment_consistency'] = 1 - user_stats['std_sentiment'].fillna(0.5)
        user_stats['nickname'] = '用户_' + user_stats['userId'].astype(str)
        
        positive_counts = df[df['sentiment_type'] == '积极'].groupby('virtual_user').size().reset_index(name='positive_count')
        negative_counts = df[df['sentiment_type'] == '消极'].groupby('virtual_user').size().reset_index(name='negative_count')
        neutral_counts = df[df['sentiment_type'] == '中性'].groupby('virtual_user').size().reset_index(name='neutral_count')
        
        positive_counts = positive_counts.rename(columns={'virtual_user': 'userId'})
        negative_counts = negative_counts.rename(columns={'virtual_user': 'userId'})
        neutral_counts = neutral_counts.rename(columns={'virtual_user': 'userId'})
        
        user_stats = user_stats.merge(
            positive_counts, 
            on='userId', how='left'
        ).merge(
            negative_counts, 
            on='userId', how='left'
        ).merge(
            neutral_counts, 
            on='userId', how='left'
        )
        
        user_stats['positive_count'] = user_stats['positive_count'].fillna(0)
        user_stats['negative_count'] = user_stats['negative_count'].fillna(0)
        user_stats['neutral_count'] = user_stats['neutral_count'].fillna(0)
        
        user_stats['positive_ratio'] = user_stats['positive_count'] / user_stats['comment_count']
        user_stats['negative_ratio'] = user_stats['negative_count'] / user_stats['comment_count']
        user_stats['neutral_ratio'] = user_stats['neutral_count'] / user_stats['comment_count']
        
        user_stats['dominant_sentiment'] = user_stats[['positive_ratio', 'negative_ratio', 'neutral_ratio']].idxmax(axis=1)
        user_stats['dominant_sentiment'] = user_stats['dominant_sentiment'].replace({
            'positive_ratio': '积极',
            'negative_ratio': '消极', 
            'neutral_ratio': '中性'
        })
        
        return user_stats
    
    def segment_users(self, user_stats):
        user_stats = user_stats.copy()
        
        comment_median = user_stats['comment_count'].median()
        length_median = user_stats['avg_comment_length'].median()
        sentiment_median = user_stats['avg_sentiment'].median()
        
        user_stats['user_segment'] = '普通用户'
        
        user_stats.loc[user_stats['comment_count'] >= comment_median * 2, 'user_segment'] = '高活跃用户'
        
        user_stats.loc[
            (user_stats['avg_sentiment'] < 0.4) & 
            (user_stats['negative_ratio'] > 0.3), 
            'user_segment'
        ] = '情绪偏负面用户'
        
        user_stats.loc[
            (user_stats['avg_sentiment'] > 0.65) & 
            (user_stats['positive_ratio'] > 0.5), 
            'user_segment'
        ] = '情绪偏积极用户'
        
        user_stats.loc[
            (user_stats['neutral_ratio'] > 0.5) & 
            (user_stats['comment_count'] <= comment_median), 
            'user_segment'
        ] = '中性路人'
        
        user_stats.loc[
            (user_stats['avg_comment_length'] >= length_median * 1.5) & 
            (user_stats['comment_count'] >= comment_median), 
            'user_segment'
        ] = '深度评论用户'
        
        return user_stats
    
    def get_segment_summary(self, user_stats):
        segment_summary = user_stats.groupby('user_segment').agg({
            'userId': 'count',
            'comment_count': ['mean', 'sum'],
            'avg_comment_length': 'mean',
            'avg_sentiment': 'mean',
            'positive_ratio': 'mean',
            'negative_ratio': 'mean',
            'neutral_ratio': 'mean'
        }).reset_index()
        
        segment_summary.columns = [
            'user_segment', 'user_count', 'avg_comments_per_user', 
            'total_comments', 'avg_comment_length', 'avg_sentiment',
            'avg_positive_ratio', 'avg_negative_ratio', 'avg_neutral_ratio'
        ]
        
        segment_summary['percentage'] = segment_summary['user_count'] / segment_summary['user_count'].sum() * 100
        
        return segment_summary
    
    def get_behavior_analysis(self, df):
        analysis = {}
        
        analysis['avg_comment_length'] = df['comment_length'].mean()
        analysis['median_comment_length'] = df['comment_length'].median()
        analysis['max_comment_length'] = df['comment_length'].max()
        analysis['min_comment_length'] = df['comment_length'].min()
        
        length_bins = [0, 10, 30, 50, 100, 200, float('inf')]
        length_labels = ['极短(<10)', '短(10-30)', '中等(30-50)', '较长(50-100)', '长(100-200)', '超长(>200)']
        df['length_category'] = pd.cut(df['comment_length'], bins=length_bins, labels=length_labels)
        analysis['length_distribution'] = df['length_category'].value_counts().to_dict()
        
        sentiment_by_length = df.groupby('length_category')['sentiment_score'].agg(['mean', 'count']).reset_index()
        analysis['sentiment_by_length'] = sentiment_by_length.to_dict('records')
        
        if 'likedCount' in df.columns:
            df['likedCount'] = pd.to_numeric(df['likedCount'], errors='coerce').fillna(0)
            analysis['avg_likes'] = df['likedCount'].mean()
            analysis['total_likes'] = df['likedCount'].sum()
            
            correlation, p_value = stats.pearsonr(
                df['comment_length'].fillna(df['comment_length'].mean()),
                df['likedCount'].fillna(0)
            )
            analysis['length_likes_correlation'] = correlation
            
            high_like_threshold = df['likedCount'].quantile(0.9)
            high_like_comments = df[df['likedCount'] >= high_like_threshold]
            analysis['high_like_avg_sentiment'] = high_like_comments['sentiment_score'].mean()
            analysis['low_like_avg_sentiment'] = df[df['likedCount'] < high_like_threshold]['sentiment_score'].mean()
        
        return analysis


class UserVisualizer:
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
    
    def plot_user_segments(self, segment_summary, filename='user_segments.png'):
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        ax1 = axes[0, 0]
        colors = plt.cm.Set3(np.linspace(0, 1, len(segment_summary)))
        wedges, texts, autotexts = ax1.pie(
            segment_summary['user_count'],
            labels=segment_summary['user_segment'],
            colors=colors,
            autopct='%1.1f%%',
            startangle=90
        )
        ax1.set_title('用户分层占比')
        
        ax2 = axes[0, 1]
        segments = segment_summary['user_segment'].tolist()
        x_pos = range(len(segments))
        ax2.bar(x_pos, segment_summary['avg_comments_per_user'], color='#3498db', alpha=0.7)
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(segments, rotation=45, ha='right')
        ax2.set_ylabel('平均评论数')
        ax2.set_title('各分层用户平均评论数')
        
        ax3 = axes[1, 0]
        ax3.barh(x_pos, segment_summary['avg_sentiment'], color='#2ecc71', alpha=0.7)
        ax3.set_yticks(x_pos)
        ax3.set_yticklabels(segments)
        ax3.set_xlabel('平均情感得分')
        ax3.set_title('各分层用户情感倾向')
        ax3.set_xlim([0, 1])
        
        ax4 = axes[1, 1]
        x = np.arange(len(segments))
        width = 0.25
        
        ax4.bar(x - width, segment_summary['avg_positive_ratio'], width, label='积极', color='#2ecc71', alpha=0.7)
        ax4.bar(x, segment_summary['avg_neutral_ratio'], width, label='中性', color='#f39c12', alpha=0.7)
        ax4.bar(x + width, segment_summary['avg_negative_ratio'], width, label='消极', color='#e74c3c', alpha=0.7)
        
        ax4.set_xlabel('用户分层')
        ax4.set_ylabel('比例')
        ax4.set_title('各分层用户情感类型分布')
        ax4.set_xticks(x)
        ax4.set_xticklabels(segments, rotation=45, ha='right')
        ax4.legend()
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_comment_length_distribution(self, df, filename='length_distribution.png'):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        ax1 = axes[0, 0]
        ax1.hist(df['comment_length'], bins=30, color='#3498db', alpha=0.7, edgecolor='white')
        ax1.set_xlabel('评论长度')
        ax1.set_ylabel('评论数量')
        ax1.set_title('评论长度分布直方图')
        ax1.axvline(df['comment_length'].mean(), color='red', linestyle='--', label='均值')
        ax1.axvline(df['comment_length'].median(), color='green', linestyle='--', label='中位数')
        ax1.legend()
        
        ax2 = axes[0, 1]
        length_counts = df['length_category'].value_counts()
        colors = plt.cm.Paired(np.linspace(0, 1, len(length_counts)))
        ax2.bar(range(len(length_counts)), length_counts.values, color=colors, alpha=0.7)
        ax2.set_xticks(range(len(length_counts)))
        ax2.set_xticklabels(length_counts.index, rotation=45, ha='right')
        ax2.set_ylabel('评论数量')
        ax2.set_title('评论长度分类分布')
        
        for i, v in enumerate(length_counts.values):
            ax2.text(i, v + max(length_counts.values) * 0.01, str(v), ha='center')
        
        ax3 = axes[1, 0]
        length_sentiment = df.groupby('length_category')['sentiment_score'].mean().reindex(length_counts.index)
        ax3.plot(range(len(length_sentiment)), length_sentiment.values, 'o-', color='#9b59b6', linewidth=2, markersize=8)
        ax3.fill_between(range(len(length_sentiment)), length_sentiment.values, alpha=0.3, color='#9b59b6')
        ax3.set_xticks(range(len(length_sentiment)))
        ax3.set_xticklabels(length_sentiment.index, rotation=45, ha='right')
        ax3.set_ylabel('平均情感得分')
        ax3.set_title('不同长度评论的情感倾向')
        ax3.set_ylim([0, 1])
        ax3.grid(True, alpha=0.3)
        
        ax4 = axes[1, 1]
        ax4.scatter(df['comment_length'], df['sentiment_score'], alpha=0.3, s=10, c='#3498db')
        ax4.set_xlabel('评论长度')
        ax4.set_ylabel('情感得分')
        ax4.set_title('评论长度与情感得分散点图')
        ax4.set_ylim([0, 1])
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_engagement_analysis(self, df, user_stats, filename='engagement_analysis.png'):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        ax1 = axes[0, 0]
        ax1.hist(user_stats['comment_count'], bins=20, color='#2ecc71', alpha=0.7, edgecolor='white')
        ax1.set_xlabel('评论数')
        ax1.set_ylabel('用户数')
        ax1.set_title('用户评论数分布')
        ax1.axvline(user_stats['comment_count'].mean(), color='red', linestyle='--', label='均值')
        ax1.legend()
        
        ax2 = axes[0, 1]
        ax2.scatter(user_stats['avg_comment_length'], user_stats['comment_count'], 
                   alpha=0.5, s=30, c=user_stats['avg_sentiment'], cmap='RdYlGn')
        ax2.set_xlabel('平均评论长度')
        ax2.set_ylabel('评论数')
        ax2.set_title('用户活跃度与评论长度关系')
        plt.colorbar(ax2.collections[0], ax=ax2, label='平均情感得分')
        
        ax3 = axes[1, 0]
        if 'likedCount' in df.columns:
            df['likedCount'] = pd.to_numeric(df['likedCount'], errors='coerce').fillna(0)
            like_bins = [0, 1, 5, 10, 50, 100, float('inf')]
            like_labels = ['0', '1-5', '6-10', '11-50', '51-100', '>100']
            df['like_category'] = pd.cut(df['likedCount'], bins=like_bins, labels=like_labels)
            like_sentiment = df.groupby('like_category')['sentiment_score'].mean()
            
            colors = plt.cm.YlOrRd(np.linspace(0.3, 0.8, len(like_sentiment)))
            bars = ax3.bar(range(len(like_sentiment)), like_sentiment.values, color=colors, alpha=0.7)
            ax3.set_xticks(range(len(like_sentiment)))
            ax3.set_xticklabels(like_sentiment.index)
            ax3.set_ylabel('平均情感得分')
            ax3.set_title('不同点赞数评论的情感倾向')
            ax3.set_ylim([0, 1])
            
            for bar in bars:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                        f'{height:.2f}', ha='center', va='bottom')
        
        ax4 = axes[1, 1]
        sentiment_by_length = df.groupby('length_category')['likedCount'].mean()
        sentiment_by_length = sentiment_by_length.reindex(df['length_category'].cat.categories)
        bars = ax4.barh(range(len(sentiment_by_length)), sentiment_by_length.values, color='#9b59b6', alpha=0.7)
        ax4.set_yticks(range(len(sentiment_by_length)))
        ax4.set_yticklabels(sentiment_by_length.index)
        ax4.set_xlabel('平均点赞数')
        ax4.set_title('不同长度评论的平均点赞数')
        
        for i, v in enumerate(sentiment_by_length.values):
            ax4.text(v + max(sentiment_by_length.values) * 0.01, i, f'{v:.1f}', va='center')
        
        plt.tight_layout()
        return self.save_figure(filename)
