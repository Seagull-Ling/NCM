import sys
import os
import pandas as pd

print("="*70)
print("网易云音乐乐评情感分析系统 - 完整流程测试")
print("="*70)

print("\n[1/5] 加载核心模块...")
try:
    from core_analyzer import DataLoader, SentimentAnalyzer, TextProcessor, Visualizer
    from trend_analyzer import TrendAnalyzer, TrendVisualizer
    from user_profiler import UserProfiler, UserVisualizer
    from topic_miner import TopicMiner, TopicVisualizer
    from music_recommender import SimpleRecommender
    print("[OK] 所有核心模块加载成功")
except Exception as e:
    print(f"[ERROR] 模块加载失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n[2/5] 加载测试数据...")
data_loader = DataLoader()
sentiment_analyzer = SentimentAnalyzer()

test_file = 'allcomments.csv'
if os.path.exists(test_file):
    print(f"[OK] 找到数据文件: {test_file}")
    df = data_loader.load_comments(test_file)
    print(f"[OK] 加载了 {len(df)} 条评论")
else:
    print(f"[WARN] 未找到 {test_file}，使用测试数据")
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
    df = pd.DataFrame({'content': test_comments})
    df['userId'] = None
    df['nickname'] = None
    df['likedCount'] = 0
    df['time'] = None
    df = data_loader._standardize_dataframe(df)
    print(f"[OK] 创建了 {len(df)} 条测试评论")

print("\n[3/5] 执行情感分析...")
df = sentiment_analyzer.analyze_dataframe(df)
print(f"[OK] 情感分析完成")
print(f"     情感分布: {df['sentiment_type'].value_counts().to_dict()}")
print(f"     平均情感得分: {df['sentiment_score'].mean():.4f}")

print("\n[4/5] 执行趋势分析...")
trend_analyzer = TrendAnalyzer()
df_trend = trend_analyzer.analyze_by_sequence(df, window_size=5)
shifts = trend_analyzer.detect_emotion_shifts(df_trend, window_size=5)
negative_periods = trend_analyzer.detect_negative_periods(df_trend)
print(f"[OK] 趋势分析完成")
print(f"     检测到 {len(shifts['negative_shifts'])} 次负向波动")
print(f"     检测到 {len(shifts['positive_shifts'])} 次正向波动")
print(f"     检测到 {len(negative_periods['negative_periods'])} 个负面情绪集中时段")

print("\n[5/5] 执行用户画像、话题挖掘和推荐...")
user_profiler = UserProfiler()
user_stats = user_profiler.aggregate_user_stats(df)
user_stats = user_profiler.segment_users(user_stats)
segment_summary = user_profiler.get_segment_summary(user_stats)
print(f"[OK] 用户画像分析完成")
print(f"     用户分层统计:")
for _, row in segment_summary.iterrows():
    print(f"       - {row['user_segment']}: {row['user_count']} 用户 ({row['percentage']:.1f}%)")

topic_miner = TopicMiner(data_loader.stopwords)
high_freq = topic_miner.get_high_freq_keywords(df, top_n=10)
tfidf_keywords = topic_miner.extract_tfidf_keywords(df, top_n=10)
sentiment_keywords = topic_miner.analyze_sentiment_keywords(df, min_freq=1)
print(f"[OK] 话题挖掘完成")
print(f"     高频关键词Top5: {high_freq['keywords'][:5]}")
print(f"     TF-IDF关键词Top5: {tfidf_keywords['keywords'][:5]}")

recommender = SimpleRecommender(data_loader.stopwords)
profile = recommender.analyze_song_profile(df)
similar_recs = recommender.generate_demo_recommendations(profile, recommendation_type='similar')
opposite_recs = recommender.generate_demo_recommendations(profile, recommendation_type='opposite')
print(f"[OK] 推荐系统完成")
print(f"     当前歌曲情感: {profile['sentiment_type']}")
print(f"     生成了 {len(similar_recs)} 首相似情感推荐")
print(f"     生成了 {len(opposite_recs)} 首不同情感推荐")

print("\n" + "="*70)
print("完整流程测试通过！")
print("="*70)

print("\n" + "-"*70)
print("系统概览")
print("-"*70)
print("""
【新增模块说明】

1. core_analyzer.py - 核心分析模块
   - DataLoader: 数据加载和预处理
   - SentimentAnalyzer: 情感分析（使用SnowNLP）
   - TextProcessor: 文本处理和分词
   - Visualizer: 基础可视化（情感分布图等）

2. trend_analyzer.py - 情感趋势分析模块
   - TrendAnalyzer: 趋势分析（按序列、分箱、情绪波动检测）
   - TrendVisualizer: 趋势可视化（折线图、面积图、波动检测图）
   - 新增功能：
     * 按评论顺序的情感趋势
     * 情绪波动检测（正负向波动点）
     * 负面情绪集中时段检测
     * 各情感类型累计趋势对比

3. user_profiler.py - 用户画像分析模块
   - UserProfiler: 用户统计和分层
   - UserVisualizer: 用户画像可视化
   - 新增功能：
     * 用户评论行为统计（评论数、平均长度）
     * 用户情感倾向分析
     * 用户分层：高活跃用户、情绪偏负面/正面用户、中性路人、深度评论用户

4. topic_miner.py - 热门话题挖掘模块
   - TopicMiner: 关键词提取和分析
   - TopicVisualizer: 话题可视化
   - 新增功能：
     * 高频关键词Top榜
     * TF-IDF核心关键词提取
     * 情感关联关键词分析（偏正面/负面/中性关键词）
     * 二元词组分析
     * 词云图生成

5. music_recommender.py - 音乐推荐模块
   - SimpleRecommender: 简单推荐系统
   - 新增功能：
     * 歌曲情感画像分析
     * 相似情感推荐（情感+关键词相似度）
     * 不同情感推荐（对比体验）

6. app.py - Flask Web应用入口
   - 主页面：文件上传或使用示例数据
   - 结果页面：展示所有分析结果
   - API接口：支持程序化调用

7. templates/ - HTML模板
   - index.html: 上传页面
   - results.html: 结果展示页面

【启动方式】
1. 确保已激活conda环境: conda activate test1
2. 运行: python app.py
3. 浏览器访问: http://127.0.0.1:5000

【所需依赖】
- flask>=2.0.0 (Web框架)
- pandas>=1.3.0 (数据处理)
- numpy>=1.20.0 (数值计算)
- matplotlib>=3.4.0 (可视化)
- snownlp>=0.12.3 (情感分析)
- jieba>=0.42.1 (中文分词)
- wordcloud>=1.8.0 (词云生成)
- scikit-learn>=0.24.0 (TF-IDF、相似度计算)
- scipy>=1.7.0 (统计分析)
- openpyxl>=3.0.0 (Excel读取)
- xlrd>=2.0.0 (旧版Excel支持)
- werkzeug>=2.0.0 (Flask依赖)

【完整流程】
数据读取 → 情感分析 → 趋势展示 → 关键词分析 → 推荐 → 页面展示
""")
