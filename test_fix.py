import pandas as pd
from core_analyzer import DataLoader, SentimentAnalyzer

print("="*60)
print("测试修复后的数据加载")
print("="*60)

data_loader = DataLoader()
sentiment_analyzer = SentimentAnalyzer()

test_file = 'allcomments.csv'

print(f"\n[1] 测试加载文件: {test_file}")
try:
    df = data_loader.load_comments(test_file)
    print(f"[OK] 成功加载 {len(df)} 条评论")
    print(f"\n前5条评论预览:")
    for i in range(min(5, len(df))):
        content = df.iloc[i]['content']
        preview = content[:100].replace('\n', ' ') + ('...' if len(content) > 100 else '')
        print(f"  [{i+1}] {preview}")
except Exception as e:
    print(f"[ERROR] 加载失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print(f"\n[2] 测试情感分析...")
try:
    df = sentiment_analyzer.analyze_dataframe(df)
    print(f"[OK] 情感分析完成")
    print(f"情感分布: {df['sentiment_type'].value_counts().to_dict()}")
    print(f"平均情感得分: {df['sentiment_score'].mean():.4f}")
except Exception as e:
    print(f"[ERROR] 情感分析失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n[3] 检查第一条评论是否正确解析...")
print(f"第一条评论内容: {df.iloc[0]['content'][:200]}...")
print(f"第一条评论情感得分: {df.iloc[0]['sentiment_score']:.4f}")
print(f"第一条评论情感类型: {df.iloc[0]['sentiment_type']}")

print("\n" + "="*60)
print("所有测试通过！")
print("="*60)
