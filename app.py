import os
import sys
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from src.preprocess import TextPreprocessor, load_jobs_data, load_resumes_data
from src.feature_extract import CombinedFeatureExtractor
from src.match import JobMatcher
from src.recommend import DatabaseManager, Recommender


app = Flask(__name__)
app.secret_key = 'job_matching_secret_key_2024'


db_manager = None
recommender = None
preprocessor = None
matcher = None
feature_extractor = None
jobs_df = None
resumes_df = None
job_vectors = None
resume_vectors = None


def initialize_system():
    global db_manager, recommender, preprocessor, matcher, feature_extractor
    global jobs_df, resumes_df, job_vectors, resume_vectors
    
    print("正在初始化系统...")
    
    db_manager = DatabaseManager()
    recommender = Recommender(db_manager)
    preprocessor = TextPreprocessor()
    matcher = JobMatcher()
    
    try:
        jobs_df = load_jobs_data()
        resumes_df = load_resumes_data()
        
        jobs_processed = preprocessor.preprocess_dataframe(
            jobs_df, 
            ['requirements', 'description']
        )
        
        resumes_processed = preprocessor.preprocess_dataframe(
            resumes_df, 
            ['skills', 'experience', 'projects']
        )
        
        for idx, row in jobs_processed.iterrows():
            db_manager.add_job(
                job_id=row['job_id'],
                job_title=row['job_title'],
                company=row.get('company'),
                location=row.get('location'),
                salary=row.get('salary'),
                requirements=row.get('requirements'),
                description=row.get('description'),
                requirements_processed=row.get('requirements_processed'),
                description_processed=row.get('description_processed')
            )
        
        for idx, row in resumes_processed.iterrows():
            db_manager.add_resume(
                resume_id=row['resume_id'],
                name=row['name'],
                age=row.get('age'),
                education=row.get('education'),
                major=row.get('major'),
                skills=row.get('skills'),
                experience=row.get('experience'),
                projects=row.get('projects'),
                skills_processed=row.get('skills_processed'),
                experience_processed=row.get('experience_processed'),
                projects_processed=row.get('projects_processed')
            )
        
        job_texts = jobs_processed['requirements_processed'].tolist()
        job_tokens = [text.split() for text in job_texts]
        
        resume_texts = []
        for idx, row in resumes_processed.iterrows():
            combined_text = ' '.join([
                str(row.get('skills_processed', '')),
                str(row.get('experience_processed', '')),
                str(row.get('projects_processed', ''))
            ])
            resume_texts.append(combined_text)
        
        resume_tokens = [text.split() for text in resume_texts]
        
        all_texts = job_texts + resume_texts
        all_tokens = job_tokens + resume_tokens
        
        feature_extractor = CombinedFeatureExtractor(
            tfidf_max_features=500,
            word2vec_size=100
        )
        feature_extractor.fit(all_texts, all_tokens)
        
        job_vectors = feature_extractor.transform(job_texts, job_tokens)
        resume_vectors = feature_extractor.transform(resume_texts, resume_tokens)
        
        db_manager.clear_all_matches()
        
        job_ids = jobs_df['job_id'].tolist()
        job_requirements = jobs_df['requirements'].tolist()
        resume_ids = resumes_df['resume_id'].tolist()
        
        for i, (job_vec, job_req, job_id) in enumerate(zip(job_vectors, job_requirements, job_ids)):
            matches = matcher.match_job_to_resumes(
                job_vec, job_req,
                resume_vectors, resume_texts,
                resume_ids
            )
            
            for match in matches:
                db_manager.add_match(
                    job_id=job_id,
                    resume_id=match['resume_id'],
                    cosine_score=match['cosine_score'],
                    keyword_score=match['keyword_score'],
                    total_score=match['total_score']
                )
        
        print("系统初始化完成！")
        return True
        
    except Exception as e:
        print(f"系统初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return False


@app.route('/')
def index():
    if db_manager is None:
        return render_template('error.html', message="系统尚未初始化，请先运行初始化程序")
    
    stats = db_manager.get_match_statistics()
    all_jobs = db_manager.get_all_jobs()
    all_resumes = db_manager.get_all_resumes()
    
    return render_template('index.html', 
                          stats=stats, 
                          jobs=all_jobs, 
                          resumes=all_resumes)


@app.route('/jobs')
def jobs():
    if db_manager is None:
        return render_template('error.html', message="系统尚未初始化")
    
    all_jobs = db_manager.get_all_jobs()
    return render_template('jobs.html', jobs=all_jobs)


@app.route('/job/<int:job_id>')
def job_detail(job_id):
    if db_manager is None:
        return render_template('error.html', message="系统尚未初始化")
    
    job = db_manager.get_job(job_id)
    if job is None:
        return render_template('error.html', message=f"岗位ID {job_id} 不存在")
    
    recommendations = recommender.recommend_resumes_for_job(job_id, top_n=10)
    return render_template('job_detail.html', job=job, recommendations=recommendations)


@app.route('/resumes')
def resumes():
    if db_manager is None:
        return render_template('error.html', message="系统尚未初始化")
    
    all_resumes = db_manager.get_all_resumes()
    return render_template('resumes.html', resumes=all_resumes)


@app.route('/resume/<int:resume_id>')
def resume_detail(resume_id):
    if db_manager is None:
        return render_template('error.html', message="系统尚未初始化")
    
    resume = db_manager.get_resume(resume_id)
    if resume is None:
        return render_template('error.html', message=f"简历ID {resume_id} 不存在")
    
    recommendations = recommender.recommend_jobs_for_resume(resume_id, top_n=10)
    return render_template('resume_detail.html', resume=resume, recommendations=recommendations)


@app.route('/match')
def match_page():
    if db_manager is None:
        return render_template('error.html', message="系统尚未初始化")
    
    all_jobs = db_manager.get_all_jobs()
    all_resumes = db_manager.get_all_resumes()
    
    return render_template('match.html', jobs=all_jobs, resumes=all_resumes)


@app.route('/api/match/resume', methods=['POST'])
def api_match_resume():
    if db_manager is None:
        return jsonify({'success': False, 'message': '系统尚未初始化'})
    
    data = request.json
    resume_id = data.get('resume_id')
    top_n = data.get('top_n', 10)
    min_score = data.get('min_score', 0.0)
    
    if resume_id is None:
        return jsonify({'success': False, 'message': '请提供简历ID'})
    
    try:
        resume_id = int(resume_id)
        recommendations = recommender.recommend_jobs_for_resume(resume_id, top_n=top_n, min_score=min_score)
        
        resume = db_manager.get_resume(resume_id)
        
        return jsonify({
            'success': True,
            'resume': resume,
            'recommendations': recommendations
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/match/job', methods=['POST'])
def api_match_job():
    if db_manager is None:
        return jsonify({'success': False, 'message': '系统尚未初始化'})
    
    data = request.json
    job_id = data.get('job_id')
    top_n = data.get('top_n', 10)
    min_score = data.get('min_score', 0.0)
    
    if job_id is None:
        return jsonify({'success': False, 'message': '请提供岗位ID'})
    
    try:
        job_id = int(job_id)
        recommendations = recommender.recommend_resumes_for_job(job_id, top_n=top_n, min_score=min_score)
        
        job = db_manager.get_job(job_id)
        
        return jsonify({
            'success': True,
            'job': job,
            'recommendations': recommendations
        })
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/stats')
def api_stats():
    if db_manager is None:
        return jsonify({'success': False, 'message': '系统尚未初始化'})
    
    stats = db_manager.get_match_statistics()
    return jsonify({'success': True, 'stats': stats})


def create_templates():
    templates_dir = os.path.join(current_dir, 'templates')
    if not os.path.exists(templates_dir):
        os.makedirs(templates_dir)
    
    base_html = '''
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{% block title %}招聘信息文本分析与岗位匹配推荐系统{% endblock %}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        body {
            padding-top: 60px;
            background-color: #f8f9fa;
        }
        .navbar-brand {
            font-weight: bold;
        }
        .card {
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        .score-bar {
            height: 20px;
            background-color: #e9ecef;
            border-radius: 10px;
            overflow: hidden;
        }
        .score-fill {
            height: 100%;
            background: linear-gradient(90deg, #007bff, #28a745);
            border-radius: 10px;
            transition: width 0.3s ease;
        }
        .match-item {
            padding: 15px;
            border-bottom: 1px solid #dee2e6;
        }
        .match-item:last-child {
            border-bottom: none;
        }
        .highlight {
            background-color: #fff3cd;
            padding: 2px 6px;
            border-radius: 3px;
        }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-primary fixed-top">
        <div class="container">
            <a class="navbar-brand" href="{{ url_for('index') }}">
                🏢 招聘匹配系统
            </a>
            <button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navbarNav">
                <span class="navbar-toggler-icon"></span>
            </button>
            <div class="collapse navbar-collapse" id="navbarNav">
                <ul class="navbar-nav ms-auto">
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('index') }}">首页</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('jobs') }}">岗位列表</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('resumes') }}">简历列表</a>
                    </li>
                    <li class="nav-item">
                        <a class="nav-link" href="{{ url_for('match_page') }}">智能匹配</a>
                    </li>
                </ul>
            </div>
        </div>
    </nav>

    <div class="container mt-4">
        {% block content %}{% endblock %}
    </div>

    <footer class="bg-dark text-white mt-5 py-4">
        <div class="container text-center">
            <p class="mb-0">© 2024 基于NLP的招聘信息文本分析与岗位匹配推荐系统</p>
        </div>
    </footer>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>
    {% block scripts %}{% endblock %}
</body>
</html>
'''
    
    index_html = '''
{% extends "base.html" %}

{% block title %}首页 - 招聘信息文本分析与岗位匹配推荐系统{% endblock %}

{% block content %}
<div class="jumbotron bg-light p-5 rounded mb-5">
    <h1 class="display-4">欢迎使用招聘匹配系统</h1>
    <p class="lead">基于自然语言处理技术，实现简历与岗位的智能匹配推荐</p>
    <hr class="my-4">
    <p>系统采用TF-IDF结合Word2Vec进行特征提取，使用余弦相似度计算匹配度，并支持关键词加权匹配规则。</p>
    <div class="d-flex gap-3">
        <a class="btn btn-primary btn-lg" href="{{ url_for('match_page') }}" role="button">开始匹配 →</a>
        <a class="btn btn-outline-secondary btn-lg" href="{{ url_for('jobs') }}" role="button">浏览岗位</a>
    </div>
</div>

<div class="row">
    <div class="col-md-4">
        <div class="card">
            <div class="card-header bg-primary text-white">
                <h5 class="mb-0">📊 系统统计</h5>
            </div>
            <div class="card-body">
                <div class="row text-center">
                    <div class="col-6 mb-3">
                        <h3 class="text-primary">{{ stats.job_count }}</h3>
                        <p class="text-muted mb-0">岗位数量</p>
                    </div>
                    <div class="col-6 mb-3">
                        <h3 class="text-success">{{ stats.resume_count }}</h3>
                        <p class="text-muted mb-0">简历数量</p>
                    </div>
                    <div class="col-6 mb-3">
                        <h3 class="text-info">{{ stats.match_count }}</h3>
                        <p class="text-muted mb-0">匹配记录</p>
                    </div>
                    <div class="col-6 mb-3">
                        <h3 class="text-warning">{{ "%.2f"|format(stats.avg_score) }}</h3>
                        <p class="text-muted mb-0">平均匹配度</p>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <div class="col-md-4">
        <div class="card">
            <div class="card-header bg-success text-white">
                <h5 class="mb-0">💼 热门岗位</h5>
            </div>
            <div class="card-body">
                {% if jobs %}
                    {% for job in jobs[:5] %}
                        <div class="match-item">
                            <h6 class="mb-1">
                                <a href="{{ url_for('job_detail', job_id=job.job_id) }}" class="text-decoration-none">
                                    {{ job.job_title }}
                                </a>
                            </h6>
                            <p class="text-muted small mb-0">{{ job.company }} · {{ job.location }}</p>
                            <p class="text-primary small mb-0">{{ job.salary }}</p>
                        </div>
                    {% endfor %}
                {% else %}
                    <p class="text-muted text-center">暂无岗位数据</p>
                {% endif %}
            </div>
        </div>
    </div>
    
    <div class="col-md-4">
        <div class="card">
            <div class="card-header bg-info text-white">
                <h5 class="mb-0">👥 人才库</h5>
            </div>
            <div class="card-body">
                {% if resumes %}
                    {% for resume in resumes[:5] %}
                        <div class="match-item">
                            <h6 class="mb-1">
                                <a href="{{ url_for('resume_detail', resume_id=resume.resume_id) }}" class="text-decoration-none">
                                    {{ resume.name }}
                                </a>
                            </h6>
                            <p class="text-muted small mb-0">{{ resume.education }} · {{ resume.major }}</p>
                            <p class="text-secondary small mb-0">{{ resume.skills[:50] }}...</p>
                        </div>
                    {% endfor %}
                {% else %}
                    <p class="text-muted text-center">暂无简历数据</p>
                {% endif %}
            </div>
        </div>
    </div>
</div>

<div class="row mt-4">
    <div class="col-12">
        <div class="card">
            <div class="card-header bg-secondary text-white">
                <h5 class="mb-0">🔧 系统功能</h5>
            </div>
            <div class="card-body">
                <div class="row">
                    <div class="col-md-3">
                        <div class="text-center p-3">
                            <h3>📝</h3>
                            <h6>文本预处理</h6>
                            <p class="text-muted small">支持中文分词、去停用词、文本清洗</p>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="text-center p-3">
                            <h3>🔤</h3>
                            <h6>特征提取</h6>
                            <p class="text-muted small">TF-IDF + Word2Vec 组合特征</p>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="text-center p-3">
                            <h3>⚖️</h3>
                            <h6>相似度计算</h6>
                            <p class="text-muted small">余弦相似度 + 关键词加权规则</p>
                        </div>
                    </div>
                    <div class="col-md-3">
                        <div class="text-center p-3">
                            <h3>💾</h3>
                            <h6>数据存储</h6>
                            <p class="text-muted small">SQLite数据库持久化存储</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}
'''
    
    jobs_html = '''
{% extends "base.html" %}

{% block title %}岗位列表 - 招聘信息文本分析与岗位匹配推荐系统{% endblock %}

{% block content %}
<div class="d-flex justify-content-between align-items-center mb-4">
    <h2>💼 岗位列表</h2>
    <a href="{{ url_for('match_page') }}" class="btn btn-primary">智能匹配</a>
</div>

{% if jobs %}
    <div class="row">
        {% for job in jobs %}
            <div class="col-md-6">
                <div class="card h-100">
                    <div class="card-body">
                        <div class="d-flex justify-content-between align-items-start">
                            <div>
                                <h5 class="card-title">
                                    <a href="{{ url_for('job_detail', job_id=job.job_id) }}" class="text-decoration-none">
                                        {{ job.job_title }}
                                    </a>
                                </h5>
                                <h6 class="card-subtitle mb-2 text-muted">{{ job.company }}</h6>
                            </div>
                            <span class="badge bg-primary">ID: {{ job.job_id }}</span>
                        </div>
                        
                        <div class="row mt-3">
                            <div class="col-6">
                                <p class="mb-1"><strong>📍 地点:</strong> {{ job.location or '待定' }}</p>
                            </div>
                            <div class="col-6">
                                <p class="mb-1"><strong>💰 薪资:</strong> {{ job.salary or '面议' }}</p>
                            </div>
                        </div>
                        
                        {% if job.requirements %}
                            <p class="mt-3 mb-0">
                                <strong>📋 要求:</strong><br>
                                <small class="text-muted">{{ job.requirements[:150] }}{% if job.requirements|length > 150 %}...{% endif %}</small>
                            </p>
                        {% endif %}
                    </div>
                    <div class="card-footer bg-transparent">
                        <a href="{{ url_for('job_detail', job_id=job.job_id) }}" class="btn btn-outline-primary btn-sm">
                            查看详情 & 匹配简历
                        </a>
                    </div>
                </div>
            </div>
        {% endfor %}
    </div>
{% else %}
    <div class="alert alert-info">
        <p class="mb-0">暂无岗位数据。请确保系统已正确初始化并加载了岗位数据。</p>
    </div>
{% endif %}
{% endblock %}
'''
    
    job_detail_html = '''
{% extends "base.html" %}

{% block title %}{{ job.job_title }} - 岗位详情{% endblock %}

{% block content %}
<div class="mb-4">
    <a href="{{ url_for('jobs') }}" class="btn btn-outline-secondary btn-sm mb-3">← 返回岗位列表</a>
</div>

<div class="row">
    <div class="col-md-4">
        <div class="card sticky-top" style="top: 80px;">
            <div class="card-header bg-primary text-white">
                <h5 class="mb-0">📋 岗位信息</h5>
            </div>
            <div class="card-body">
                <h4 class="mb-3">{{ job.job_title }}</h4>
                <p class="text-muted mb-2"><strong>公司:</strong> {{ job.company or '待定' }}</p>
                <p class="text-muted mb-2"><strong>地点:</strong> {{ job.location or '待定' }}</p>
                <p class="text-muted mb-2"><strong>薪资:</strong> {{ job.salary or '面议' }}</p>
                
                <hr>
                
                {% if job.requirements %}
                    <h6 class="mb-2">📝 岗位要求:</h6>
                    <p class="text-muted small">{{ job.requirements }}</p>
                {% endif %}
                
                {% if job.description %}
                    <h6 class="mb-2 mt-3">📖 岗位描述:</h6>
                    <p class="text-muted small">{{ job.description }}</p>
                {% endif %}
            </div>
        </div>
    </div>
    
    <div class="col-md-8">
        <div class="card">
            <div class="card-header bg-success text-white d-flex justify-content-between align-items-center">
                <h5 class="mb-0">🎯 匹配简历推荐</h5>
                <span class="badge bg-light text-dark">共 {{ recommendations|length }} 份</span>
            </div>
            <div class="card-body">
                {% if recommendations %}
                    {% for rec in recommendations %}
                        <div class="match-item">
                            <div class="d-flex justify-content-between align-items-start">
                                <div>
                                    <h6 class="mb-1">
                                        <a href="{{ url_for('resume_detail', resume_id=rec.resume_id) }}" class="text-decoration-none">
                                            {{ rec.name }}
                                        </a>
                                        <span class="badge bg-secondary ms-2">ID: {{ rec.resume_id }}</span>
                                    </h6>
                                    <p class="text-muted small mb-1">
                                        {{ rec.education }} · {{ rec.major }}
                                    </p>
                                    <p class="text-secondary small mb-0">
                                        <strong>技能:</strong> {{ rec.skills[:100] }}{% if rec.skills|length > 100 %}...{% endif %}
                                    </p>
                                </div>
                                <div class="text-end">
                                    <h3 class="text-primary mb-0">{{ "%.2f"|format(rec.total_score * 100) }}%</h3>
                                    <p class="text-muted small mb-0">匹配度</p>
                                </div>
                            </div>
                            
                            <div class="mt-3">
                                <div class="d-flex gap-4 text-center">
                                    <div class="flex-fill">
                                        <div class="score-bar">
                                            <div class="score-fill" style="width: {{ rec.cosine_score * 100 }}%; background: linear-gradient(90deg, #007bff, #17a2b8);"></div>
                                        </div>
                                        <p class="text-muted small mt-1 mb-0">
                                            <strong>余弦相似度:</strong> {{ "%.2f"|format(rec.cosine_score * 100) }}%
                                        </p>
                                    </div>
                                    <div class="flex-fill">
                                        <div class="score-bar">
                                            <div class="score-fill" style="width: {{ rec.keyword_score * 100 }}%; background: linear-gradient(90deg, #28a745, #20c997);"></div>
                                        </div>
                                        <p class="text-muted small mt-1 mb-0">
                                            <strong>关键词匹配:</strong> {{ "%.2f"|format(rec.keyword_score * 100) }}%
                                        </p>
                                    </div>
                                </div>
                            </div>
                        </div>
                    {% endfor %}
                {% else %}
                    <p class="text-muted text-center py-5">暂无匹配的简历</p>
                {% endif %}
            </div>
        </div>
    </div>
</div>
{% endblock %}
'''
    
    resumes_html = '''
{% extends "base.html" %}

{% block title %}简历列表 - 招聘信息文本分析与岗位匹配推荐系统{% endblock %}

{% block content %}
<div class="d-flex justify-content-between align-items-center mb-4">
    <h2>👥 简历列表</h2>
    <a href="{{ url_for('match_page') }}" class="btn btn-primary">智能匹配</a>
</div>

{% if resumes %}
    <div class="row">
        {% for resume in resumes %}
            <div class="col-md-6">
                <div class="card h-100">
                    <div class="card-body">
                        <div class="d-flex justify-content-between align-items-start">
                            <div>
                                <h5 class="card-title">
                                    <a href="{{ url_for('resume_detail', resume_id=resume.resume_id) }}" class="text-decoration-none">
                                        {{ resume.name }}
                                    </a>
                                </h5>
                                <h6 class="card-subtitle mb-2 text-muted">
                                    {{ resume.education }} · {{ resume.major }}
                                    {% if resume.age %} · {{ resume.age }}岁{% endif %}
                                </h6>
                            </div>
                            <span class="badge bg-success">ID: {{ resume.resume_id }}</span>
                        </div>
                        
                        {% if resume.skills %}
                            <p class="mt-3 mb-0">
                                <strong>💪 技能:</strong><br>
                                <small class="text-muted">{{ resume.skills[:150] }}{% if resume.skills|length > 150 %}...{% endif %}</small>
                            </p>
                        {% endif %}
                        
                        {% if resume.experience %}
                            <p class="mt-2 mb-0">
                                <strong>📋 经验:</strong><br>
                                <small class="text-muted">{{ resume.experience[:100] }}{% if resume.experience|length > 100 %}...{% endif %}</small>
                            </p>
                        {% endif %}
                    </div>
                    <div class="card-footer bg-transparent">
                        <a href="{{ url_for('resume_detail', resume_id=resume.resume_id) }}" class="btn btn-outline-success btn-sm">
                            查看详情 & 匹配岗位
                        </a>
                    </div>
                </div>
            </div>
        {% endfor %}
    </div>
{% else %}
    <div class="alert alert-info">
        <p class="mb-0">暂无简历数据。请确保系统已正确初始化并加载了简历数据。</p>
    </div>
{% endif %}
{% endblock %}
'''
    
    resume_detail_html = '''
{% extends "base.html" %}

{% block title %}{{ resume.name }} - 简历详情{% endblock %}

{% block content %}
<div class="mb-4">
    <a href="{{ url_for('resumes') }}" class="btn btn-outline-secondary btn-sm mb-3">← 返回简历列表</a>
</div>

<div class="row">
    <div class="col-md-4">
        <div class="card sticky-top" style="top: 80px;">
            <div class="card-header bg-success text-white">
                <h5 class="mb-0">👤 简历信息</h5>
            </div>
            <div class="card-body">
                <h4 class="mb-3">{{ resume.name }}</h4>
                <p class="text-muted mb-2">
                    <strong>年龄:</strong> {{ resume.age or '待定' }}岁
                </p>
                <p class="text-muted mb-2">
                    <strong>学历:</strong> {{ resume.education or '待定' }}
                </p>
                <p class="text-muted mb-2">
                    <strong>专业:</strong> {{ resume.major or '待定' }}
                </p>
                
                <hr>
                
                {% if resume.skills %}
                    <h6 class="mb-2">💪 技能:</h6>
                    <p class="text-muted small">{{ resume.skills }}</p>
                {% endif %}
                
                {% if resume.experience %}
                    <h6 class="mb-2 mt-3">📋 工作经验:</h6>
                    <p class="text-muted small">{{ resume.experience }}</p>
                {% endif %}
                
                {% if resume.projects %}
                    <h6 class="mb-2 mt-3">🚀 项目经验:</h6>
                    <p class="text-muted small">{{ resume.projects }}</p>
                {% endif %}
            </div>
        </div>
    </div>
    
    <div class="col-md-8">
        <div class="card">
            <div class="card-header bg-primary text-white d-flex justify-content-between align-items-center">
                <h5 class="mb-0">🎯 匹配岗位推荐</h5>
                <span class="badge bg-light text-dark">共 {{ recommendations|length }} 个</span>
            </div>
            <div class="card-body">
                {% if recommendations %}
                    {% for rec in recommendations %}
                        <div class="match-item">
                            <div class="d-flex justify-content-between align-items-start">
                                <div>
                                    <h6 class="mb-1">
                                        <a href="{{ url_for('job_detail', job_id=rec.job_id) }}" class="text-decoration-none">
                                            {{ rec.job_title }}
                                        </a>
                                        <span class="badge bg-secondary ms-2">ID: {{ rec.job_id }}</span>
                                    </h6>
                                    <p class="text-muted small mb-1">
                                        {{ rec.company }} · {{ rec.location }}
                                    </p>
                                    <p class="text-primary small mb-0">
                                        <strong>薪资:</strong> {{ rec.salary }}
                                    </p>
                                </div>
                                <div class="text-end">
                                    <h3 class="text-primary mb-0">{{ "%.2f"|format(rec.total_score * 100) }}%</h3>
                                    <p class="text-muted small mb-0">匹配度</p>
                                </div>
                            </div>
                            
                            <div class="mt-3">
                                <div class="d-flex gap-4 text-center">
                                    <div class="flex-fill">
                                        <div class="score-bar">
                                            <div class="score-fill" style="width: {{ rec.cosine_score * 100 }}%; background: linear-gradient(90deg, #007bff, #17a2b8);"></div>
                                        </div>
                                        <p class="text-muted small mt-1 mb-0">
                                            <strong>余弦相似度:</strong> {{ "%.2f"|format(rec.cosine_score * 100) }}%
                                        </p>
                                    </div>
                                    <div class="flex-fill">
                                        <div class="score-bar">
                                            <div class="score-fill" style="width: {{ rec.keyword_score * 100 }}%; background: linear-gradient(90deg, #28a745, #20c997);"></div>
                                        </div>
                                        <p class="text-muted small mt-1 mb-0">
                                            <strong>关键词匹配:</strong> {{ "%.2f"|format(rec.keyword_score * 100) }}%
                                        </p>
                                    </div>
                                </div>
                            </div>
                        </div>
                    {% endfor %}
                {% else %}
                    <p class="text-muted text-center py-5">暂无匹配的岗位</p>
                {% endif %}
            </div>
        </div>
    </div>
</div>
{% endblock %}
'''
    
    match_html = '''
{% extends "base.html" %}

{% block title %}智能匹配 - 招聘信息文本分析与岗位匹配推荐系统{% endblock %}

{% block content %}
<div class="jumbotron bg-light p-5 rounded mb-5">
    <h2 class="display-5 text-center mb-4">🎯 智能匹配</h2>
    <p class="lead text-center">选择简历或岗位，系统将为您智能匹配最合适的岗位或简历</p>
</div>

<div class="row">
    <div class="col-md-6">
        <div class="card">
            <div class="card-header bg-success text-white">
                <h5 class="mb-0">👤 为简历匹配岗位</h5>
            </div>
            <div class="card-body">
                <form id="resumeMatchForm">
                    <div class="mb-3">
                        <label for="resumeSelect" class="form-label">选择简历</label>
                        <select class="form-select" id="resumeSelect" required>
                            <option value="">请选择简历...</option>
                            {% for resume in resumes %}
                                <option value="{{ resume.resume_id }}">
                                    {{ resume.name }} ({{ resume.education }} - {{ resume.major }})
                                </option>
                            {% endfor %}
                        </select>
                    </div>
                    <div class="row">
                        <div class="col-md-6 mb-3">
                            <label for="resumeTopN" class="form-label">推荐数量</label>
                            <select class="form-select" id="resumeTopN">
                                <option value="5">前5个</option>
                                <option value="10" selected>前10个</option>
                                <option value="20">前20个</option>
                            </select>
                        </div>
                        <div class="col-md-6 mb-3">
                            <label for="resumeMinScore" class="form-label">最低匹配度</label>
                            <select class="form-select" id="resumeMinScore">
                                <option value="0.0">无限制</option>
                                <option value="0.3">30%</option>
                                <option value="0.5">50%</option>
                                <option value="0.7">70%</option>
                            </select>
                        </div>
                    </div>
                    <button type="submit" class="btn btn-success w-100">
                        🔍 开始匹配岗位
                    </button>
                </form>
            </div>
        </div>
    </div>
    
    <div class="col-md-6">
        <div class="card">
            <div class="card-header bg-primary text-white">
                <h5 class="mb-0">💼 为岗位匹配简历</h5>
            </div>
            <div class="card-body">
                <form id="jobMatchForm">
                    <div class="mb-3">
                        <label for="jobSelect" class="form-label">选择岗位</label>
                        <select class="form-select" id="jobSelect" required>
                            <option value="">请选择岗位...</option>
                            {% for job in jobs %}
                                <option value="{{ job.job_id }}">
                                    {{ job.job_title }} ({{ job.company }} - {{ job.location }})
                                </option>
                            {% endfor %}
                        </select>
                    </div>
                    <div class="row">
                        <div class="col-md-6 mb-3">
                            <label for="jobTopN" class="form-label">推荐数量</label>
                            <select class="form-select" id="jobTopN">
                                <option value="5">前5个</option>
                                <option value="10" selected>前10个</option>
                                <option value="20">前20个</option>
                            </select>
                        </div>
                        <div class="col-md-6 mb-3">
                            <label for="jobMinScore" class="form-label">最低匹配度</label>
                            <select class="form-select" id="jobMinScore">
                                <option value="0.0">无限制</option>
                                <option value="0.3">30%</option>
                                <option value="0.5">50%</option>
                                <option value="0.7">70%</option>
                            </select>
                        </div>
                    </div>
                    <button type="submit" class="btn btn-primary w-100">
                        🔍 开始匹配简历
                    </button>
                </form>
            </div>
        </div>
    </div>
</div>

<div class="mt-5" id="resultsSection" style="display: none;">
    <div class="card">
        <div class="card-header bg-info text-white d-flex justify-content-between align-items-center">
            <h5 class="mb-0" id="resultsTitle">匹配结果</h5>
            <button class="btn btn-outline-light btn-sm" onclick="clearResults()">
                清除结果
            </button>
        </div>
        <div class="card-body" id="resultsBody">
        </div>
    </div>
</div>
{% endblock %}

{% block scripts %}
<script>
    function clearResults() {
        document.getElementById('resultsSection').style.display = 'none';
        document.getElementById('resultsBody').innerHTML = '';
    }
    
    function renderRecommendations(recommendations, type) {
        if (!recommendations || recommendations.length === 0) {
            return '<p class="text-muted text-center py-5">暂无匹配结果</p>';
        }
        
        let html = '';
        recommendations.forEach(function(rec, index) {
            html += '<div class="match-item">';
            html += '<div class="d-flex justify-content-between align-items-start">';
            html += '<div>';
            
            if (type === 'jobs') {
                html += '<h6 class="mb-1">';
                html += '<a href="/job/' + rec.job_id + '" class="text-decoration-none">';
                html += rec.job_title;
                html += '</a>';
                html += '<span class="badge bg-secondary ms-2">ID: ' + rec.job_id + '</span>';
                html += '</h6>';
                html += '<p class="text-muted small mb-1">' + rec.company + ' · ' + rec.location + '</p>';
                html += '<p class="text-primary small mb-0"><strong>薪资:</strong> ' + rec.salary + '</p>';
            } else {
                html += '<h6 class="mb-1">';
                html += '<a href="/resume/' + rec.resume_id + '" class="text-decoration-none">';
                html += rec.name;
                html += '</a>';
                html += '<span class="badge bg-secondary ms-2">ID: ' + rec.resume_id + '</span>';
                html += '</h6>';
                html += '<p class="text-muted small mb-1">' + rec.education + ' · ' + rec.major + '</p>';
                html += '<p class="text-secondary small mb-0"><strong>技能:</strong> ' + (rec.skills ? rec.skills.substring(0, 100) : '暂无') + '...</p>';
            }
            
            html += '</div>';
            html += '<div class="text-end">';
            html += '<h3 class="text-primary mb-0">' + (rec.total_score * 100).toFixed(2) + '%</h3>';
            html += '<p class="text-muted small mb-0">匹配度</p>';
            html += '</div>';
            html += '</div>';
            
            html += '<div class="mt-3">';
            html += '<div class="d-flex gap-4 text-center">';
            html += '<div class="flex-fill">';
            html += '<div class="score-bar">';
            html += '<div class="score-fill" style="width: ' + (rec.cosine_score * 100) + '%; background: linear-gradient(90deg, #007bff, #17a2b8);"></div>';
            html += '</div>';
            html += '<p class="text-muted small mt-1 mb-0"><strong>余弦相似度:</strong> ' + (rec.cosine_score * 100).toFixed(2) + '%</p>';
            html += '</div>';
            html += '<div class="flex-fill">';
            html += '<div class="score-bar">';
            html += '<div class="score-fill" style="width: ' + (rec.keyword_score * 100) + '%; background: linear-gradient(90deg, #28a745, #20c997);"></div>';
            html += '</div>';
            html += '<p class="text-muted small mt-1 mb-0"><strong>关键词匹配:</strong> ' + (rec.keyword_score * 100).toFixed(2) + '%</p>';
            html += '</div>';
            html += '</div>';
            html += '</div>';
            html += '</div>';
        });
        
        return html;
    }
    
    document.getElementById('resumeMatchForm').addEventListener('submit', function(e) {
        e.preventDefault();
        
        const resumeId = document.getElementById('resumeSelect').value;
        const topN = document.getElementById('resumeTopN').value;
        const minScore = document.getElementById('resumeMinScore').value;
        
        if (!resumeId) {
            alert('请选择简历');
            return;
        }
        
        fetch('/api/match/resume', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                resume_id: parseInt(resumeId),
                top_n: parseInt(topN),
                min_score: parseFloat(minScore)
            })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                document.getElementById('resultsSection').style.display = 'block';
                document.getElementById('resultsTitle').textContent = 
                    '为简历 "' + data.resume.name + '" 匹配的岗位推荐 (共 ' + data.recommendations.length + ' 个)';
                document.getElementById('resultsBody').innerHTML = 
                    renderRecommendations(data.recommendations, 'jobs');
            } else {
                alert('匹配失败: ' + data.message);
            }
        })
        .catch(error => {
            console.error('Error:', error);
            alert('匹配失败，请稍后重试');
        });
    });
    
    document.getElementById('jobMatchForm').addEventListener('submit', function(e) {
        e.preventDefault();
        
        const jobId = document.getElementById('jobSelect').value;
        const topN = document.getElementById('jobTopN').value;
        const minScore = document.getElementById('jobMinScore').value;
        
        if (!jobId) {
            alert('请选择岗位');
            return;
        }
        
        fetch('/api/match/job', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                job_id: parseInt(jobId),
                top_n: parseInt(topN),
                min_score: parseFloat(minScore)
            })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                document.getElementById('resultsSection').style.display = 'block';
                document.getElementById('resultsTitle').textContent = 
                    '为岗位 "' + data.job.job_title + '" 匹配的简历推荐 (共 ' + data.recommendations.length + ' 份)';
                document.getElementById('resultsBody').innerHTML = 
                    renderRecommendations(data.recommendations, 'resumes');
            } else {
                alert('匹配失败: ' + data.message);
            }
        })
        .catch(error => {
            console.error('Error:', error);
            alert('匹配失败，请稍后重试');
        });
    });
</script>
{% endblock %}
'''
    
    error_html = '''
{% extends "base.html" %}

{% block title %}错误 - 招聘信息文本分析与岗位匹配推荐系统{% endblock %}

{% block content %}
<div class="row justify-content-center mt-5">
    <div class="col-md-6">
        <div class="card text-center">
            <div class="card-header bg-danger text-white">
                <h5 class="mb-0">❌ 系统错误</h5>
            </div>
            <div class="card-body py-5">
                <div class="text-danger display-1 mb-4">⚠️</div>
                <h4 class="mb-3">发生错误</h4>
                <p class="text-muted">{{ message }}</p>
                <hr class="my-4">
                <div class="d-flex justify-content-center gap-3">
                    <a href="{{ url_for('index') }}" class="btn btn-primary">返回首页</a>
                    <button class="btn btn-outline-secondary" onclick="history.back()">返回上一页</button>
                </div>
            </div>
        </div>
    </div>
</div>
{% endblock %}
'''
    
    with open(os.path.join(templates_dir, 'base.html'), 'w', encoding='utf-8') as f:
        f.write(base_html)
    
    with open(os.path.join(templates_dir, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(index_html)
    
    with open(os.path.join(templates_dir, 'jobs.html'), 'w', encoding='utf-8') as f:
        f.write(jobs_html)
    
    with open(os.path.join(templates_dir, 'job_detail.html'), 'w', encoding='utf-8') as f:
        f.write(job_detail_html)
    
    with open(os.path.join(templates_dir, 'resumes.html'), 'w', encoding='utf-8') as f:
        f.write(resumes_html)
    
    with open(os.path.join(templates_dir, 'resume_detail.html'), 'w', encoding='utf-8') as f:
        f.write(resume_detail_html)
    
    with open(os.path.join(templates_dir, 'match.html'), 'w', encoding='utf-8') as f:
        f.write(match_html)
    
    with open(os.path.join(templates_dir, 'error.html'), 'w', encoding='utf-8') as f:
        f.write(error_html)
    
    print("模板文件创建完成！")


if __name__ == '__main__':
    create_templates()
    
    print("正在初始化系统...")
    initialize_success = initialize_system()
    
    if initialize_success:
        print("\n系统初始化完成！")
        print("启动Flask Web服务器...")
        print("请在浏览器中访问: http://127.0.0.1:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("\n系统初始化失败，无法启动Web服务器。")
        print("请检查数据文件是否存在且格式正确。")
