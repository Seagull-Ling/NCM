import sys
import os
import pandas as pd

print("="*60)
print("开始测试模块导入...")
print("="*60)

try:
    from core_analyzer import DataLoader, SentimentAnalyzer, TextProcessor, Visualizer
    print("[OK] core_analyzer 模块导入成功")
except Exception as e:
    print(f"[ERROR] core_analyzer 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    from trend_analyzer import TrendAnalyzer, TrendVisualizer
    print("[OK] trend_analyzer 模块导入成功")
except Exception as e:
    print(f"[ERROR] trend_analyzer 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    from user_profiler import UserProfiler, UserVisualizer
    print("[OK] user_profiler 模块导入成功")
except Exception as e:
    print(f"[ERROR] user_profiler 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    from topic_miner import TopicMiner, TopicVisualizer
    print("[OK] topic_miner 模块导入成功")
except Exception as e:
    print(f"[ERROR] topic_miner 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    from music_recommender import MusicRecommender, SimpleRecommender
    print("[OK] music_recommender 模块导入成功")
except Exception as e:
    print(f"[ERROR] music_recommender 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("开始测试数据加载和情感分析...")
print("="*60)

data_loader = DataLoader()
sentiment_analyzer = SentimentAnalyzer()

test_comments = [
    "这首歌真的太好听了，让我想起了很多美好的回忆",
    "旋律优美，歌词动人，是我最近最喜欢的一首歌",
    "说实话，这首歌并没有想象中的那么好",
    "听了一遍就不想再听了，感觉很一般",
    "歌词写得很有深意，值得反复品味",
    "节奏很欢快，听了让人心情愉悦",
    "这是我今年听到的最好听的歌曲之一",
    "可能是我欣赏不来吧，感觉这首歌很奇怪",
    "单曲循环了好几天，越听越有味道",
    "编曲很有创意，歌手的演绎也很到位"
]

test_df = pd.DataFrame({'content': test_comments})
test_df['userId'] = None
test_df['nickname'] = None
test_df['likedCount'] = 0
test_df['time'] = None
test_df = data_loader._standardize_dataframe(test_df)

print(f"[OK] 测试数据创建成功，共 {len(test_df)} 条评论")

test_df = sentiment_analyzer.analyze_dataframe(test_df)
print(f"[OK] 情感分析完成")
print(f"\n情感分布:")
print(test_df['sentiment_type'].value_counts())
print(f"\n平均情感得分: {test_df['sentiment_score'].mean():.4f}")

print("\n" + "="*60)
print("开始测试趋势分析...")
print("="*60)

trend_analyzer = TrendAnalyzer()
df_trend = trend_analyzer.analyze_by_sequence(test_df, window_size=3)
print(f"[OK] 序列趋势分析完成")

shifts = trend_analyzer.detect_emotion_shifts(df_trend, window_size=3)
print(f"[OK] 情绪波动检测完成")
print(f"检测到 {len(shifts['negative_shifts'])} 次负向波动, {len(shifts['positive_shifts'])} 次正向波动")

print("\n" + "="*60)
print("开始测试用户画像...")
print("="*60)

user_profiler = UserProfiler()
user_stats = user_profiler.aggregate_user_stats(test_df)
user_stats = user_profiler.segment_users(user_stats)
segment_summary = user_profiler.get_segment_summary(user_stats)
print(f"[OK] 用户分层分析完成")
print(f"\n用户分层统计:")
print(segment_summary[['user_segment', 'user_count', 'percentage']])

print("\n" + "="*60)
print("开始测试话题挖掘...")
print("="*60)

topic_miner = TopicMiner(data_loader.stopwords)
high_freq = topic_miner.get_high_freq_keywords(test_df, top_n=10)
print(f"[OK] 高频关键词提取完成")
print(f"\nTop10 高频关键词: {high_freq['keywords']}")

tfidf_keywords = topic_miner.extract_tfidf_keywords(test_df, top_n=10)
print(f"[OK] TF-IDF关键词提取完成")
print(f"Top10 TF-IDF关键词: {tfidf_keywords['keywords']}")

sentiment_keywords = topic_miner.analyze_sentiment_keywords(test_df, min_freq=1)
print(f"[OK] 情感关联关键词分析完成")
print(f"正面关键词: {[k['word'] for k in sentiment_keywords['positive_keywords'][:5]]}")
print(f"负面关键词: {[k['word'] for k in sentiment_keywords['negative_keywords'][:5]]}")

print("\n" + "="*60)
print("开始测试推荐系统...")
print("="*60)

recommender = SimpleRecommender(data_loader.stopwords)
profile = recommender.analyze_song_profile(test_df)
print(f"[OK] 歌曲画像分析完成")
print(f"歌曲情感类型: {profile['sentiment_type']}")
print(f"平均情感得分: {profile['avg_sentiment']:.4f}")
print(f"核心关键词: {profile['keywords'][:5]}")

similar_recs = recommender.generate_demo_recommendations(profile, recommendation_type='similar')
print(f"\n[OK] 相似情感推荐完成")
print(f"推荐了 {len(similar_recs)} 首歌曲")

opposite_recs = recommender.generate_demo_recommendations(profile, recommendation_type='opposite')
print(f"[OK] 不同情感推荐完成")
print(f"推荐了 {len(opposite_recs)} 首歌曲")

print("\n" + "="*60)
print("所有模块测试通过！")
print("="*60)
