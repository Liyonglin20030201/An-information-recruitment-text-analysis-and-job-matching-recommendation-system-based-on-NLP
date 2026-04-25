# -*- coding: utf-8 -*-
import os
import sqlite3
import sys
from datetime import datetime

import pandas as pd
import numpy as np


class DatabaseManager:
    def __init__(self, db_path=None):
        if db_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(current_dir)
            db_path = os.path.join(parent_dir, 'data', 'job_matching.db')
        self.db_path = db_path
        
        self._job_matches_cache = {}
        self._resume_matches_cache = {}
        self._cache_ttl = 300
        
        self._init_database()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _clear_cache(self):
        self._job_matches_cache.clear()
        self._resume_matches_cache.clear()

    def _check_and_update_matches_table(self, cursor):
        cursor.execute("PRAGMA table_info(matches)")
        columns = [col['name'] for col in cursor.fetchall()]
        
        cursor.execute("PRAGMA index_list(matches)")
        indexes = cursor.fetchall()
        
        has_new_unique = False
        for idx in indexes:
            cursor.execute(f"PRAGMA index_info({idx['name']})")
            idx_info = cursor.fetchall()
            idx_columns = [col['name'] for col in idx_info]
            if idx_columns == ['job_id', 'resume_id']:
                has_new_unique = True
                break
        
        if not has_new_unique:
            print("检测到旧的表结构，正在更新 matches 表的唯一约束...")
            
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS matches_new (
                    match_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id INTEGER NOT NULL,
                    resume_id INTEGER NOT NULL,
                    cosine_score REAL NOT NULL,
                    keyword_score REAL NOT NULL,
                    total_score REAL NOT NULL,
                    match_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    is_active INTEGER DEFAULT 1,
                    FOREIGN KEY (job_id) REFERENCES jobs (job_id),
                    FOREIGN KEY (resume_id) REFERENCES resumes (resume_id),
                    UNIQUE (job_id, resume_id)
                )
            ''')
            
            try:
                cursor.execute('''
                    INSERT INTO matches_new (job_id, resume_id, cosine_score, keyword_score, total_score, match_date, is_active)
                    SELECT job_id, resume_id, cosine_score, keyword_score, total_score, match_date, is_active
                    FROM matches
                ''')
            except:
                pass
            
            cursor.execute('DROP TABLE IF EXISTS matches')
            cursor.execute('ALTER TABLE matches_new RENAME TO matches')
            
            print("matches 表更新完成，唯一约束已改为 (job_id, resume_id)")

    def _init_database(self):
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS jobs (
                job_id INTEGER PRIMARY KEY,
                job_title TEXT NOT NULL,
                company TEXT,
                location TEXT,
                salary TEXT,
                requirements TEXT,
                description TEXT,
                requirements_processed TEXT,
                description_processed TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS resumes (
                resume_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                age INTEGER,
                education TEXT,
                major TEXT,
                skills TEXT,
                experience TEXT,
                projects TEXT,
                skills_processed TEXT,
                experience_processed TEXT,
                projects_processed TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        self._check_and_update_matches_table(cursor)

        cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_job_id ON matches (job_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_resume_id ON matches (resume_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_total_score ON matches (total_score)')

        conn.commit()
        conn.close()

    def add_job(self, job_id, job_title, company=None, location=None, salary=None,
                requirements=None, description=None, requirements_processed=None,
                description_processed=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO jobs 
            (job_id, job_title, company, location, salary, requirements, description, 
             requirements_processed, description_processed, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (job_id, job_title, company, location, salary, requirements, description,
              requirements_processed, description_processed))
        conn.commit()
        conn.close()

    def add_resume(self, resume_id, name, age=None, education=None, major=None,
                   skills=None, experience=None, projects=None, skills_processed=None,
                   experience_processed=None, projects_processed=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO resumes 
            (resume_id, name, age, education, major, skills, experience, projects,
             skills_processed, experience_processed, projects_processed, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (resume_id, name, age, education, major, skills, experience, projects,
              skills_processed, experience_processed, projects_processed))
        conn.commit()
        conn.close()

    def add_match(self, job_id, resume_id, cosine_score, keyword_score, total_score,
                  batch_id=None, weighted_score=None, passed_filter=True,
                  filter_reason='', weight_config_snapshot=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO matches 
            (job_id, resume_id, cosine_score, keyword_score, total_score, match_date)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (job_id, resume_id, cosine_score, keyword_score, total_score))
        
        if batch_id is None:
            batch_id = f"REAL_TIME_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        if weighted_score is None:
            weighted_score = total_score
        
        import json
        config_json = json.dumps(weight_config_snapshot, ensure_ascii=False) if weight_config_snapshot else None
        
        cursor.execute('''
            INSERT INTO match_history 
            (batch_id, job_id, resume_id, cosine_score, keyword_score, total_score, 
             weighted_score, passed_filter, filter_reason, weight_config_snapshot)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (batch_id, job_id, resume_id, cosine_score, keyword_score, total_score,
              weighted_score, 1 if passed_filter else 0, filter_reason, config_json))
        
        conn.commit()
        conn.close()
        
        self._clear_cache()

    def get_job(self, job_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM jobs WHERE job_id = ?', (job_id,))
        job = cursor.fetchone()
        conn.close()
        return dict(job) if job else None

    def get_resume(self, resume_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM resumes WHERE resume_id = ?', (resume_id,))
        resume = cursor.fetchone()
        conn.close()
        return dict(resume) if resume else None

    def get_all_jobs(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM jobs ORDER BY job_id')
        jobs = cursor.fetchall()
        conn.close()
        return [dict(job) for job in jobs]

    def get_all_resumes(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM resumes ORDER BY resume_id')
        resumes = cursor.fetchall()
        conn.close()
        return [dict(resume) for resume in resumes]

    def get_matches_for_job(self, job_id, top_n=None, min_score=None):
        conn = self._get_connection()
        cursor = conn.cursor()

        sql = '''
            SELECT m.*, r.name, r.education, r.major, r.skills
            FROM matches m
            JOIN resumes r ON m.resume_id = r.resume_id
            WHERE m.job_id = ? AND m.is_active = 1
        '''
        params = [job_id]

        if min_score is not None:
            sql += ' AND m.total_score >= ?'
            params.append(min_score)

        sql += ' ORDER BY m.total_score DESC'

        if top_n is not None:
            sql += ' LIMIT ?'
            params.append(top_n)

        cursor.execute(sql, params)
        matches = cursor.fetchall()
        conn.close()
        return [dict(match) for match in matches]

    def get_matches_for_resume(self, resume_id, top_n=None, min_score=None):
        conn = self._get_connection()
        cursor = conn.cursor()

        sql = '''
            SELECT m.*, j.job_title, j.company, j.location, j.salary
            FROM matches m
            JOIN jobs j ON m.job_id = j.job_id
            WHERE m.resume_id = ? AND m.is_active = 1
        '''
        params = [resume_id]

        if min_score is not None:
            sql += ' AND m.total_score >= ?'
            params.append(min_score)

        sql += ' ORDER BY m.total_score DESC'

        if top_n is not None:
            sql += ' LIMIT ?'
            params.append(top_n)

        cursor.execute(sql, params)
        matches = cursor.fetchall()
        conn.close()
        return [dict(match) for match in matches]

    def clear_all_matches(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM matches')
        conn.commit()
        conn.close()

    def get_match_statistics(self):
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('SELECT COUNT(*) as count FROM jobs')
        job_count = cursor.fetchone()['count']

        cursor.execute('SELECT COUNT(*) as count FROM resumes')
        resume_count = cursor.fetchone()['count']

        cursor.execute('SELECT COUNT(*) as count FROM matches')
        match_count = cursor.fetchone()['count']

        cursor.execute('''
            SELECT AVG(total_score) as avg_score, 
                   MIN(total_score) as min_score, 
                   MAX(total_score) as max_score
            FROM matches
        ''')
        score_stats = cursor.fetchone()
        conn.close()

        return {
            'job_count': job_count,
            'resume_count': resume_count,
            'match_count': match_count,
            'avg_score': score_stats['avg_score'] if score_stats['avg_score'] else 0,
            'min_score': score_stats['min_score'] if score_stats['min_score'] else 0,
            'max_score': score_stats['max_score'] if score_stats['max_score'] else 0
        }


class Recommender:
    def __init__(self, db_manager=None):
        self.db_manager = db_manager if db_manager else DatabaseManager()

    def recommend_jobs_for_resume(self, resume_id, top_n=10, min_score=0.0):
        raw_matches = self.db_manager.get_matches_for_resume(resume_id, top_n, min_score)
        result = []
        for match in raw_matches:
            result.append({
                'job_id': match['job_id'],
                'job_title': match['job_title'],
                'company': match['company'],
                'location': match['location'],
                'salary': match['salary'],
                'cosine_score': round(match['cosine_score'], 4),
                'keyword_score': round(match['keyword_score'], 4),
                'total_score': round(match['total_score'], 4),
                'match_date': match['match_date']
            })
        return result

    def recommend_resumes_for_job(self, job_id, top_n=10, min_score=0.0):
        raw_matches = self.db_manager.get_matches_for_job(job_id, top_n, min_score)
        result = []
        for match in raw_matches:
            result.append({
                'resume_id': match['resume_id'],
                'name': match['name'],
                'education': match['education'],
                'major': match['major'],
                'skills': match['skills'],
                'cosine_score': round(match['cosine_score'], 4),
                'keyword_score': round(match['keyword_score'], 4),
                'total_score': round(match['total_score'], 4),
                'match_date': match['match_date']
            })
        return result

    def get_recommendation_summary(self):
        stats = self.db_manager.get_match_statistics()
        all_jobs = self.db_manager.get_all_jobs()
        all_resumes = self.db_manager.get_all_resumes()

        job_rec_map = {}
        for one_job in all_jobs:
            job_id = one_job['job_id']
            top_matches = self.recommend_resumes_for_job(job_id, top_n=3)
            job_rec_map[job_id] = {
                'job_title': one_job['job_title'],
                'company': one_job['company'],
                'top_recommendations': top_matches
            }

        resume_rec_map = {}
        for one_resume in all_resumes:
            resume_id = one_resume['resume_id']
            top_matches = self.recommend_jobs_for_resume(resume_id, top_n=3)
            resume_rec_map[resume_id] = {
                'name': one_resume['name'],
                'education': one_resume['education'],
                'top_recommendations': top_matches
            }

        return {
            'statistics': stats,
            'job_recommendations': job_rec_map,
            'resume_recommendations': resume_rec_map
        }


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.insert(0, parent_dir)

    from src.preprocess import TextPreprocessor, load_jobs_data, load_resumes_data
    from src.feature_extract import CombinedFeatureExtractor
    from src.match import JobMatcher

    print("测试推荐模块功能:")

    db = DatabaseManager()
    rec_system = Recommender(db)

    try:
        cleaner = TextPreprocessor()
        scorer = JobMatcher()

        print("\n加载和预处理数据...")
        jobs_raw = load_jobs_data()
        resumes_raw = load_resumes_data()

        jobs_clean = cleaner.preprocess_dataframe(jobs_raw, ['requirements', 'description'])
        resumes_clean = cleaner.preprocess_dataframe(resumes_raw, ['skills', 'experience', 'projects'])

        print("\n将数据存入数据库...")
        for _, row in jobs_clean.iterrows():
            db.add_job(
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

        for _, row in resumes_clean.iterrows():
            db.add_resume(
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

        print("\n准备特征向量...")
        job_text_list = jobs_clean['requirements_processed'].tolist()
        job_token_list = [txt.split() for txt in job_text_list]

        resume_text_list = []
        for _, row in resumes_clean.iterrows():
            combined = ' '.join([
                str(row.get('skills_processed', '')),
                str(row.get('experience_processed', '')),
                str(row.get('projects_processed', ''))
            ])
            resume_text_list.append(combined)
        resume_token_list = [txt.split() for txt in resume_text_list]

        all_texts = job_text_list + resume_text_list
        all_tokens = job_token_list + resume_token_list

        vectorizer = CombinedFeatureExtractor(
            tfidf_max_features=500,
            word2vec_size=100
        )
        vectorizer.fit(all_texts, all_tokens)

        job_vecs = vectorizer.transform(job_text_list, job_token_list)
        resume_vecs = vectorizer.transform(resume_text_list, resume_token_list)

        print(f"岗位向量形状: {job_vecs.shape}")
        print(f"简历向量形状: {resume_vecs.shape}")

        print("\n执行匹配并存入数据库...")
        db.clear_all_matches()

        job_id_list = jobs_raw['job_id'].tolist()
        job_req_list = jobs_raw['requirements'].tolist()
        resume_id_list = resumes_raw['resume_id'].tolist()

        for idx, (job_vec, job_req, job_id) in enumerate(zip(job_vecs, job_req_list, job_id_list)):
            match_result = scorer.match_job_to_resumes(
                job_vec, job_req,
                resume_vecs, resume_text_list,
                resume_id_list
            )
            for one_match in match_result:
                db.add_match(
                    job_id=job_id,
                    resume_id=one_match['resume_id'],
                    cosine_score=one_match['cosine_score'],
                    keyword_score=one_match['keyword_score'],
                    total_score=one_match['total_score']
                )

        print("\n测试推荐功能:")

        first_resume_id = resume_id_list[0]
        first_resume = db.get_resume(first_resume_id)
        print(f"\n为简历 {first_resume['name']} (ID: {first_resume_id}) 推荐岗位:")

        job_recs = rec_system.recommend_jobs_for_resume(first_resume_id, top_n=3)
        for rec in job_recs:
            print(f"  岗位ID: {rec['job_id']}")
            print(f"  职位: {rec['job_title']}")
            print(f"  公司: {rec['company']}")
            print(f"  地点: {rec['location']}")
            print(f"  薪资: {rec['salary']}")
            print(f"  匹配总分: {rec['total_score']} (余弦: {rec['cosine_score']}, 关键词: {rec['keyword_score']})")
            print()

        first_job_id = job_id_list[0]
        first_job = db.get_job(first_job_id)
        print(f"为岗位 {first_job['job_title']} (ID: {first_job_id}) 推荐简历:")

        resume_recs = rec_system.recommend_resumes_for_job(first_job_id, top_n=3)
        for rec in resume_recs:
            print(f"  简历ID: {rec['resume_id']}")
            print(f"  姓名: {rec['name']}")
            print(f"  学历: {rec['education']}")
            print(f"  专业: {rec['major']}")
            print(f"  技能: {rec['skills'][:100]}...")
            print(f"  匹配总分: {rec['total_score']} (余弦: {rec['cosine_score']}, 关键词: {rec['keyword_score']})")
            print()

        print("\n获取推荐统计信息:")
        summary = rec_system.get_recommendation_summary()
        stat = summary['statistics']
        print(f"  岗位数量: {stat['job_count']}")
        print(f"  简历数量: {stat['resume_count']}")
        print(f"  匹配记录数量: {stat['match_count']}")
        print(f"  平均匹配分数: {stat['avg_score']:.4f}")
        print(f"  最低匹配分数: {stat['min_score']:.4f}")
        print(f"  最高匹配分数: {stat['max_score']:.4f}")

        print("\n推荐模块测试完成!")

    except Exception as err:
        print(f"错误: {err}")
        import traceback
        traceback.print_exc()