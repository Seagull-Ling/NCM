import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from datetime import datetime
from collections import defaultdict

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class TrendAnalyzer:
    def __init__(self):
        pass
    
    def analyze_by_sequence(self, df, window_size=20):
        df = df.copy()
        df = df.reset_index(drop=True)
        df['sequence'] = df.index
        
        df['rolling_mean'] = df['sentiment_score'].rolling(window=window_size, min_periods=1).mean()
        df['rolling_std'] = df['sentiment_score'].rolling(window=window_size, min_periods=1).std()
        
        overall_mean = df['sentiment_score'].mean()
        overall_std = df['sentiment_score'].std()
        
        df['anomaly'] = np.where(
            (df['sentiment_score'] < overall_mean - 1.5 * overall_std) |
            (df['sentiment_score'] > overall_mean + 1.5 * overall_std),
            True,
            False
        )
        
        return df
    
    def analyze_by_time_bins(self, df, time_col='time', bin_size='sequence', n_bins=10):
        df = df.copy()
        
        if bin_size == 'sequence':
            df['bin'] = pd.cut(df.index, bins=n_bins, labels=False)
        else:
            if time_col in df.columns and df[time_col].notna().any():
                try:
                    df['datetime'] = pd.to_datetime(df[time_col], unit='ms', errors='coerce')
                    df['datetime'] = df['datetime'].fillna(pd.to_datetime(df[time_col], errors='coerce'))
                    
                    if bin_size == 'day':
                        df['bin'] = df['datetime'].dt.date
                    elif bin_size == 'week':
                        df['bin'] = df['datetime'].dt.to_period('W')
                    elif bin_size == 'hour':
                        df['bin'] = df['datetime'].dt.hour
                    else:
                        df['bin'] = pd.cut(df.index, bins=n_bins, labels=False)
                except:
                    df['bin'] = pd.cut(df.index, bins=n_bins, labels=False)
            else:
                df['bin'] = pd.cut(df.index, bins=n_bins, labels=False)
        
        bin_stats = df.groupby('bin').agg({
            'sentiment_score': ['mean', 'std', 'count'],
            'content': 'count'
        }).reset_index()
        
        bin_stats.columns = ['bin', 'mean_score', 'std_score', 'count', '_']
        bin_stats = bin_stats.drop('_', axis=1)
        
        return df, bin_stats
    
    def detect_emotion_shifts(self, df, window_size=20, threshold=0.3):
        df = df.copy()
        df['rolling_mean'] = df['sentiment_score'].rolling(window=window_size, min_periods=1).mean()
        
        df['mean_diff'] = df['rolling_mean'].diff()
        
        negative_shifts = df[df['mean_diff'] < -threshold].index.tolist()
        positive_shifts = df[df['mean_diff'] > threshold].index.tolist()
        
        shifts = {
            'negative_shifts': negative_shifts,
            'positive_shifts': positive_shifts,
            'negative_shift_count': len(negative_shifts),
            'positive_shift_count': len(positive_shifts)
        }
        
        return shifts
    
    def detect_negative_periods(self, df, window_size=10, negative_threshold=0.4):
        df = df.copy()
        df['rolling_mean'] = df['sentiment_score'].rolling(window=window_size, min_periods=5).mean()
        
        df['is_negative_period'] = df['rolling_mean'] < negative_threshold
        
        negative_periods = []
        in_period = False
        period_start = None
        
        for idx, row in df.iterrows():
            if row['is_negative_period'] and not in_period:
                in_period = True
                period_start = idx
            elif not row['is_negative_period'] and in_period:
                in_period = False
                if period_start is not None:
                    negative_periods.append({
                        'start_idx': period_start,
                        'end_idx': idx - 1,
                        'duration': idx - period_start,
                        'avg_score': df.loc[period_start:idx-1, 'sentiment_score'].mean()
                    })
                period_start = None
        
        if in_period and period_start is not None:
            negative_periods.append({
                'start_idx': period_start,
                'end_idx': len(df) - 1,
                'duration': len(df) - period_start,
                'avg_score': df.loc[period_start:, 'sentiment_score'].mean()
            })
        
        negative_periods.sort(key=lambda x: x['avg_score'])
        
        return {
            'negative_periods': negative_periods,
            'total_negative_periods': len(negative_periods),
            'most_negative_period': negative_periods[0] if negative_periods else None
        }


class TrendVisualizer:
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
    
    def plot_sequence_trend(self, df, filename='sequence_trend.png', window_size=20):
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        ax1 = axes[0]
        ax1.scatter(df.index, df['sentiment_score'], alpha=0.3, s=10, c='#3498db', label='原始得分')
        ax1.plot(df.index, df['rolling_mean'], color='#e74c3c', linewidth=2, label=f'{window_size}点滑动平均')
        ax1.axhline(y=0.65, color='#2ecc71', linestyle='--', alpha=0.7, label='积极阈值(0.65)')
        ax1.axhline(y=0.4, color='#f39c12', linestyle='--', alpha=0.7, label='消极阈值(0.4)')
        ax1.fill_between(df.index, 0.4, 0.65, alpha=0.1, color='#95a5a6')
        ax1.set_xlabel('评论顺序')
        ax1.set_ylabel('情感得分')
        ax1.set_title('情感得分随评论顺序变化趋势')
        ax1.legend(loc='upper right')
        ax1.set_ylim([0, 1])
        ax1.grid(True, alpha=0.3)
        
        ax2 = axes[1]
        ax2.plot(df.index, df['rolling_std'], color='#9b59b6', linewidth=1.5)
        ax2.fill_between(df.index, 0, df['rolling_std'], alpha=0.3, color='#9b59b6')
        ax2.set_xlabel('评论顺序')
        ax2.set_ylabel('标准差')
        ax2.set_title('情感波动强度（滑动标准差）')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_binned_trend(self, bin_stats, filename='binned_trend.png'):
        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        
        ax1 = axes[0]
        x = range(len(bin_stats))
        ax1.plot(x, bin_stats['mean_score'], 'o-', color='#3498db', linewidth=2, markersize=8, label='平均情感得分')
        ax1.fill_between(x, 
                         bin_stats['mean_score'] - bin_stats['std_score'].fillna(0),
                         bin_stats['mean_score'] + bin_stats['std_score'].fillna(0),
                         alpha=0.2, color='#3498db', label='±1标准差')
        ax1.axhline(y=0.5, color='#95a5a6', linestyle='--', alpha=0.7)
        ax1.set_xlabel('分组（按评论顺序）')
        ax1.set_ylabel('平均情感得分')
        ax1.set_title('分箱情感趋势图')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1])
        
        ax2 = axes[1]
        bars = ax2.bar(x, bin_stats['count'], color='#2ecc71', alpha=0.7)
        ax2.set_xlabel('分组')
        ax2.set_ylabel('评论数量')
        ax2.set_title('各分组评论数量分布')
        
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                     f'{int(height)}', ha='center', va='bottom')
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_emotion_shifts(self, df, shifts, filename='emotion_shifts.png'):
        plt.figure(figsize=(14, 6))
        
        plt.plot(df.index, df['rolling_mean'], color='#3498db', linewidth=1.5, label='滑动平均')
        
        for idx in shifts['negative_shifts']:
            plt.axvline(x=idx, color='#e74c3c', linestyle='--', alpha=0.5, linewidth=1)
        
        for idx in shifts['positive_shifts']:
            plt.axvline(x=idx, color='#2ecc71', linestyle='--', alpha=0.5, linewidth=1)
        
        plt.scatter([], [], color='#e74c3c', label='负向情绪波动点')
        plt.scatter([], [], color='#2ecc71', label='正向情绪波动点')
        
        plt.xlabel('评论顺序')
        plt.ylabel('情感得分（滑动平均）')
        plt.title('情绪波动检测')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1])
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_negative_periods(self, df, negative_info, filename='negative_periods.png'):
        plt.figure(figsize=(14, 6))
        
        plt.plot(df.index, df['rolling_mean'], color='#3498db', linewidth=1.5, label='滑动平均')
        plt.axhline(y=0.4, color='#e74c3c', linestyle='--', alpha=0.7, label='消极阈值(0.4)')
        
        for period in negative_info['negative_periods']:
            plt.axvspan(period['start_idx'], period['end_idx'], 
                       alpha=0.3, color='#e74c3c')
        
        plt.xlabel('评论顺序')
        plt.ylabel('情感得分（滑动平均）')
        plt.title('负面情绪集中时段检测')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1])
        
        plt.tight_layout()
        return self.save_figure(filename)
    
    def plot_comparative_trend(self, df, filename='comparative_trend.png'):
        df['cumulative_positive'] = (df['sentiment_type'] == '积极').cumsum()
        df['cumulative_negative'] = (df['sentiment_type'] == '消极').cumsum()
        df['cumulative_neutral'] = (df['sentiment_type'] == '中性').cumsum()
        
        plt.figure(figsize=(14, 6))
        
        plt.plot(df.index, df['cumulative_positive'], color='#2ecc71', linewidth=2, label='积极累计')
        plt.plot(df.index, df['cumulative_negative'], color='#e74c3c', linewidth=2, label='消极累计')
        plt.plot(df.index, df['cumulative_neutral'], color='#f39c12', linewidth=2, label='中性累计')
        
        plt.xlabel('评论顺序')
        plt.ylabel('累计数量')
        plt.title('各情感类型累计趋势对比')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return self.save_figure(filename)
