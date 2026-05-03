import os
import uuid
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, jsonify, session
from werkzeug.utils import secure_filename
import pandas as pd
import json

from core_analyzer import DataLoader, SentimentAnalyzer, TextProcessor, Visualizer
from trend_analyzer import TrendAnalyzer, TrendVisualizer
from user_profiler import UserProfiler, UserVisualizer
from topic_miner import TopicMiner, TopicVisualizer
from music_recommender import SimpleRecommender

app = Flask(__name__)
app.secret_key = 'ncm_sentiment_analysis_secret_key_2024'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULTS_FOLDER'] = 'results'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
app.config['STATIC_FOLDER'] = 'static'

ALLOWED_EXTENSIONS = {'csv', 'txt', 'xlsx', 'xls'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_session_id():
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    return session['session_id']

def convert_numpy_types(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy_types(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(v) for v in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif pd.isna(obj):
        return None
    else:
        return obj

def save_results_to_file(session_id, results):
    results_folder = app.config['RESULTS_FOLDER']
    if not os.path.exists(results_folder):
        os.makedirs(results_folder)
    
    results_file = os.path.join(results_folder, f'{session_id}.json')
    results_to_save = convert_numpy_types(results)
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results_to_save, f, ensure_ascii=False, indent=2)
    
    session['has_results'] = True
    session['results_session_id'] = session_id

def load_results_from_file():
    if 'results_session_id' not in session:
        return None
    
    session_id = session['results_session_id']
    results_file = os.path.join(app.config['RESULTS_FOLDER'], f'{session_id}.json')
    
    if not os.path.exists(results_file):
        return None
    
    try:
        with open(results_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except:
        return None

class AnalysisPipeline:
    def __init__(self):
        self.data_loader = DataLoader()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.text_processor = TextProcessor(self.data_loader.stopwords)
        self.visualizer = Visualizer(app.config['STATIC_FOLDER'])
        self.trend_analyzer = TrendAnalyzer()
        self.trend_visualizer = TrendVisualizer(app.config['STATIC_FOLDER'])
        self.user_profiler = UserProfiler()
        self.user_visualizer = UserVisualizer(app.config['STATIC_FOLDER'])
        self.topic_miner = TopicMiner(self.data_loader.stopwords)
        self.topic_visualizer = TopicVisualizer(app.config['STATIC_FOLDER'])
        self.recommender = SimpleRecommender(self.data_loader.stopwords)
    
    def run_full_analysis(self, file_path, session_id):
        results = {}
        
        df = self.data_loader.load_comments(file_path)
        results['basic_stats'] = {
            'total_comments': len(df),
            'avg_comment_length': df['comment_length'].mean(),
            'max_comment_length': df['comment_length'].max(),
            'min_comment_length': df['comment_length'].min()
        }
        
        df = self.sentiment_analyzer.analyze_dataframe(df)
        results['sentiment_distribution'] = df['sentiment_type'].value_counts().to_dict()
        results['avg_sentiment_score'] = df['sentiment_score'].mean()
        
        dist_plot = self.visualizer.plot_sentiment_distribution(df, f'sentiment_dist_{session_id}.png')
        score_plot = self.visualizer.plot_score_distribution(df, f'score_dist_{session_id}.png')
        results['plots'] = {
            'sentiment_distribution': dist_plot,
            'score_distribution': score_plot
        }
        
        df_trend = self.trend_analyzer.analyze_by_sequence(df, window_size=20)
        _, bin_stats = self.trend_analyzer.analyze_by_time_bins(df, n_bins=10)
        shifts = self.trend_analyzer.detect_emotion_shifts(df_trend, window_size=20)
        negative_periods = self.trend_analyzer.detect_negative_periods(df_trend)
        
        results['trend_analysis'] = {
            'total_shifts': len(shifts['negative_shifts']) + len(shifts['positive_shifts']),
            'negative_shifts': len(shifts['negative_shifts']),
            'positive_shifts': len(shifts['positive_shifts']),
            'negative_periods': len(negative_periods['negative_periods']),
            'most_negative_period': negative_periods['most_negative_period']
        }
        
        sequence_plot = self.trend_visualizer.plot_sequence_trend(
            df_trend, f'sequence_trend_{session_id}.png', window_size=20
        )
        binned_plot = self.trend_visualizer.plot_binned_trend(
            bin_stats, f'binned_trend_{session_id}.png'
        )
        shifts_plot = self.trend_visualizer.plot_emotion_shifts(
            df_trend, shifts, f'emotion_shifts_{session_id}.png'
        )
        negative_plot = self.trend_visualizer.plot_negative_periods(
            df_trend, negative_periods, f'negative_periods_{session_id}.png'
        )
        comparative_plot = self.trend_visualizer.plot_comparative_trend(
            df_trend, f'comparative_trend_{session_id}.png'
        )
        
        results['plots']['sequence_trend'] = sequence_plot
        results['plots']['binned_trend'] = binned_plot
        results['plots']['emotion_shifts'] = shifts_plot
        results['plots']['negative_periods'] = negative_plot
        results['plots']['comparative_trend'] = comparative_plot
        
        user_stats = self.user_profiler.aggregate_user_stats(df)
        user_stats = self.user_profiler.segment_users(user_stats)
        segment_summary = self.user_profiler.get_segment_summary(user_stats)
        behavior_analysis = self.user_profiler.get_behavior_analysis(df)
        
        results['user_analysis'] = {
            'segment_summary': segment_summary.to_dict('records'),
            'behavior_analysis': behavior_analysis,
            'total_users': len(user_stats)
        }
        
        user_plot = self.user_visualizer.plot_user_segments(
            segment_summary, f'user_segments_{session_id}.png'
        )
        length_plot = self.user_visualizer.plot_comment_length_distribution(
            df, f'length_distribution_{session_id}.png'
        )
        engagement_plot = self.user_visualizer.plot_engagement_analysis(
            df, user_stats, f'engagement_analysis_{session_id}.png'
        )
        
        results['plots']['user_segments'] = user_plot
        results['plots']['length_distribution'] = length_plot
        results['plots']['engagement_analysis'] = engagement_plot
        
        high_freq_keywords = self.topic_miner.get_high_freq_keywords(df, top_n=50)
        tfidf_keywords = self.topic_miner.extract_tfidf_keywords(df, top_n=30)
        sentiment_keywords = self.topic_miner.analyze_sentiment_keywords(df, min_freq=3)
        bigrams = self.topic_miner.extract_n_grams(df, n=2, top_n=20)
        
        results['topic_analysis'] = {
            'high_freq_keywords': high_freq_keywords['keywords'][:20],
            'high_freq_counts': high_freq_keywords['frequencies'][:20],
            'tfidf_keywords': tfidf_keywords['keywords'][:15],
            'tfidf_scores': tfidf_keywords['scores'][:15],
            'positive_keywords': sentiment_keywords['positive_keywords'][:10],
            'negative_keywords': sentiment_keywords['negative_keywords'][:10],
            'neutral_keywords': sentiment_keywords['neutral_keywords'][:10],
            'bigrams': bigrams['ngrams'][:15],
            'bigram_counts': bigrams['frequencies'][:15]
        }
        
        freq_plot = self.topic_visualizer.plot_keyword_freq(
            high_freq_keywords, f'keyword_freq_{session_id}.png'
        )
        tfidf_plot = self.topic_visualizer.plot_tfidf_keywords(
            tfidf_keywords, f'tfidf_keywords_{session_id}.png'
        )
        sentiment_keyword_plot = self.topic_visualizer.plot_sentiment_keywords(
            sentiment_keywords, f'sentiment_keywords_{session_id}.png'
        )
        ngram_plot = self.topic_visualizer.plot_ngrams(
            bigrams, f'ngrams_{session_id}.png'
        )
        comparison_plot = self.topic_visualizer.plot_keyword_comparison(
            high_freq_keywords, tfidf_keywords, f'keyword_comparison_{session_id}.png'
        )
        
        try:
            wordcloud_plot = self.visualizer.plot_wordcloud(
                high_freq_keywords['keyword_freq'], f'wordcloud_{session_id}.png'
            )
            results['plots']['wordcloud'] = wordcloud_plot
        except Exception as e:
            print(f"词云生成失败: {e}")
        
        results['plots']['keyword_freq'] = freq_plot
        results['plots']['tfidf_keywords'] = tfidf_plot
        results['plots']['sentiment_keywords'] = sentiment_keyword_plot
        results['plots']['ngrams'] = ngram_plot
        results['plots']['keyword_comparison'] = comparison_plot
        
        song_profile = self.recommender.analyze_song_profile(df)
        similar_recommendations = self.recommender.generate_demo_recommendations(
            song_profile, recommendation_type='similar'
        )
        opposite_recommendations = self.recommender.generate_demo_recommendations(
            song_profile, recommendation_type='opposite'
        )
        
        results['recommendations'] = {
            'current_song_profile': song_profile,
            'similar_recommendations': similar_recommendations,
            'opposite_recommendations': opposite_recommendations
        }
        
        results['dataframe'] = df
        
        return results

pipeline = AnalysisPipeline()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': '没有选择文件'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400
    
    if file and allowed_file(file.filename):
        session_id = get_session_id()
        filename = secure_filename(f"{session_id}_{file.filename}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            results = pipeline.run_full_analysis(filepath, session_id)
            
            for key in results['plots']:
                results['plots'][key] = results['plots'][key].replace('\\', '/')
            
            results_to_save = {
                'basic_stats': results['basic_stats'],
                'sentiment_distribution': results['sentiment_distribution'],
                'avg_sentiment_score': results['avg_sentiment_score'],
                'trend_analysis': results['trend_analysis'],
                'user_analysis': results['user_analysis'],
                'topic_analysis': results['topic_analysis'],
                'recommendations': results['recommendations'],
                'plots': results['plots']
            }
            
            save_results_to_file(session_id, results_to_save)
            
            return jsonify({
                'success': True,
                'redirect_url': url_for('results')
            })
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return jsonify({'error': f'分析失败: {str(e)}'}), 500
    
    return jsonify({'error': '不支持的文件格式'}), 400

@app.route('/results')
def results():
    results = load_results_from_file()
    if results is None:
        return redirect(url_for('index'))
    
    return render_template('results.html', 
                          basic_stats=results.get('basic_stats', {}),
                          sentiment_distribution=results.get('sentiment_distribution', {}),
                          avg_sentiment_score=results.get('avg_sentiment_score', 0.5),
                          trend_analysis=results.get('trend_analysis', {}),
                          user_analysis=results.get('user_analysis', {}),
                          topic_analysis=results.get('topic_analysis', {}),
                          recommendations=results.get('recommendations', {}),
                          plots=results.get('plots', {}))

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    data = request.get_json()
    
    if not data or 'comments' not in data:
        return jsonify({'error': '缺少评论数据'}), 400
    
    comments = data['comments']
    if not isinstance(comments, list):
        return jsonify({'error': '评论数据格式错误'}), 400
    
    session_id = get_session_id()
    
    df = pd.DataFrame({'content': comments})
    df['userId'] = None
    df['nickname'] = None
    df['likedCount'] = 0
    df['time'] = None
    
    df = pipeline.data_loader._standardize_dataframe(df)
    df = pipeline.sentiment_analyzer.analyze_dataframe(df)
    
    results = {
        'sentiment_distribution': df['sentiment_type'].value_counts().to_dict(),
        'avg_sentiment_score': df['sentiment_score'].mean(),
        'comments': df[['content', 'sentiment_score', 'sentiment_type']].to_dict('records')
    }
    
    return jsonify(results)

@app.route('/demo')
def demo():
    demo_file = 'allcomments.csv'
    if os.path.exists(demo_file):
        session_id = get_session_id()
        try:
            results = pipeline.run_full_analysis(demo_file, session_id)
            
            for key in results['plots']:
                results['plots'][key] = results['plots'][key].replace('\\', '/')
            
            results_to_save = {
                'basic_stats': results['basic_stats'],
                'sentiment_distribution': results['sentiment_distribution'],
                'avg_sentiment_score': results['avg_sentiment_score'],
                'trend_analysis': results['trend_analysis'],
                'user_analysis': results['user_analysis'],
                'topic_analysis': results['topic_analysis'],
                'recommendations': results['recommendations'],
                'plots': results['plots']
            }
            
            save_results_to_file(session_id, results_to_save)
            
            return redirect(url_for('results'))
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return f"演示分析失败: {str(e)}"
    
    return "演示文件不存在，请先上传数据文件"

if __name__ == '__main__':
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    if not os.path.exists(app.config['RESULTS_FOLDER']):
        os.makedirs(app.config['RESULTS_FOLDER'])
    if not os.path.exists(app.config['STATIC_FOLDER']):
        os.makedirs(app.config['STATIC_FOLDER'])
    
    app.run(debug=False, host='0.0.0.0', port=5000)
