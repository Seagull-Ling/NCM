import pandas as pd
import os

print("="*60)
print("调试数据加载问题")
print("="*60)

test_file = 'allcomments.csv'

if not os.path.exists(test_file):
    print(f"文件不存在: {test_file}")
    exit(1)

print(f"\n文件大小: {os.path.getsize(test_file)} bytes")

print("\n[1] 尝试标准 pd.read_csv (utf-8)...")
try:
    df1 = pd.read_csv(test_file, encoding='utf-8')
    print(f"成功! 列数: {len(df1.columns)}, 行数: {len(df1)}")
    print(f"列名: {df1.columns.tolist()}")
    print(f"前5行:\n{df1.head()}")
except Exception as e:
    print(f"失败: {e}")

print("\n[2] 尝试 pd.read_csv (gbk)...")
try:
    df2 = pd.read_csv(test_file, encoding='gbk')
    print(f"成功! 列数: {len(df2.columns)}, 行数: {len(df2)}")
    print(f"列名: {df2.columns.tolist()}")
except Exception as e:
    print(f"失败: {e}")

print("\n[3] 尝试 pd.read_csv without header...")
try:
    df3 = pd.read_csv(test_file, header=None, encoding='utf-8')
    print(f"成功! 列数: {len(df3.columns)}, 行数: {len(df3)}")
    print(f"前10行:\n{df3.head(10)}")
except Exception as e:
    print(f"失败: {e}")

print("\n[4] 直接读取前20行查看格式...")
with open(test_file, 'r', encoding='utf-8') as f:
    for i in range(20):
        line = f.readline()
        if not line:
            break
        print(f"[{i+1}] {repr(line[:100])}")

print("\n[5] 尝试解析带引号的多行评论...")
def parse_multiline_comments(file_path):
    comments = []
    current_comment = []
    in_quotes = False
    quote_char = None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    i = 0
    n = len(content)
    
    while i < n:
        char = content[i]
        
        if char in '"\'' and (i == 0 or content[i-1] != '\\'):
            if not in_quotes:
                in_quotes = True
                quote_char = char
            elif char == quote_char:
                in_quotes = False
                quote_char = None
        
        if char == '\n' and not in_quotes:
            comment = ''.join(current_comment).strip()
            if comment:
                comments.append(comment)
            current_comment = []
        else:
            current_comment.append(char)
        
        i += 1
    
    if current_comment:
        comment = ''.join(current_comment).strip()
        if comment:
            comments.append(comment)
    
    cleaned_comments = []
    for comment in comments:
        comment = comment.strip()
        if (comment.startswith('"') and comment.endswith('"')) or \
           (comment.startswith("'") and comment.endswith("'")):
            comment = comment[1:-1]
        if comment and len(comment) > 1:
            cleaned_comments.append(comment)
    
    return cleaned_comments

try:
    comments = parse_multiline_comments(test_file)
    print(f"成功解析 {len(comments)} 条评论")
    print("\n前10条评论:")
    for i, c in enumerate(comments[:10]):
        print(f"[{i+1}] {c[:80]}{'...' if len(c) > 80 else ''}")
except Exception as e:
    print(f"失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("调试完成")
print("="*60)
