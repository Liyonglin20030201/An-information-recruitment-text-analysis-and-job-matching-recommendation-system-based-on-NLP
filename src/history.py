import os
import json
import sqlite3
from datetime import datetime, timedelta
from collections import defaultdict


class MatchHistory:
    def __init__(self, db_path=None):
        if db_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(current_dir)
            db_path = os.path.join(parent_dir, 'data', 'job_matching.db')
        
        self.db_path = db_path
        self._ensure_tables()
    
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _ensure_tables(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS match_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id TEXT NOT NULL,
                job_id INTEGER NOT NULL,
                resume_id INTEGER NOT NULL,
                cosine_score REAL NOT NULL,
                keyword_score REAL NOT NULL,
                total_score REAL NOT NULL,
                weighted_score REAL,
                passed_filter INTEGER DEFAULT 1,
                filter_reason TEXT,
                weight_config_snapshot TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (job_id) REFERENCES jobs (job_id),
                FOREIGN KEY (resume_id) REFERENCES resumes (resume_id)
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS match_batches (
                batch_id TEXT PRIMARY KEY,
                batch_type TEXT NOT NULL,
                description TEXT,
                job_ids TEXT,
                resume_ids TEXT,
                parameters TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_history_job_id ON match_history (job_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_history_resume_id ON match_history (resume_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_history_batch_id ON match_history (batch_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_history_created_at ON match_history (created_at)')
        
        conn.commit()
        conn.close()
    
    def _generate_batch_id(self):
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        import random
        random_suffix = ''.join([str(random.randint(0, 9)) for _ in range(6)])
        return f'BATCH_{timestamp}_{random_suffix}'
    
    def create_batch(self, batch_type, description='', job_ids=None, resume_ids=None, parameters=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        batch_id = self._generate_batch_id()
        
        job_ids_json = json.dumps(job_ids) if job_ids else None
        resume_ids_json = json.dumps(resume_ids) if resume_ids else None
        parameters_json = json.dumps(parameters) if parameters else None
        
        cursor.execute('''
            INSERT INTO match_batches (batch_id, batch_type, description, job_ids, resume_ids, parameters)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (batch_id, batch_type, description, job_ids_json, resume_ids_json, parameters_json))
        
        conn.commit()
        conn.close()
        
        return batch_id
    
    def save_match_result(self, batch_id, job_id, resume_id, cosine_score, keyword_score, 
                          total_score, weighted_score=None, passed_filter=True, 
                          filter_reason='', weight_config_snapshot=None, callback=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        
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
        
        if callback is not None and callable(callback):
            callback()
    
    def save_batch_results(self, batch_id, results, callback=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        for result in results:
            config_json = json.dumps(result.get('weight_config_snapshot'), ensure_ascii=False) if result.get('weight_config_snapshot') else None
            
            cursor.execute('''
                INSERT INTO match_history 
                (batch_id, job_id, resume_id, cosine_score, keyword_score, total_score, 
                 weighted_score, passed_filter, filter_reason, weight_config_snapshot)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                batch_id, 
                result.get('job_id'), 
                result.get('resume_id'), 
                result.get('cosine_score'), 
                result.get('keyword_score'), 
                result.get('total_score'),
                result.get('weighted_score'),
                1 if result.get('passed_filter', True) else 0,
                result.get('filter_reason', ''),
                config_json
            ))
        
        conn.commit()
        conn.close()
        
        if callback is not None and callable(callback):
            callback()
    
    def get_history_by_job(self, job_id, start_date=None, end_date=None, limit=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        sql = '''
            SELECT h.*, r.name, r.education, r.major,
                   b.batch_type, b.description as batch_description
            FROM match_history h
            JOIN resumes r ON h.resume_id = r.resume_id
            JOIN match_batches b ON h.batch_id = b.batch_id
            WHERE h.job_id = ?
        '''
        params = [job_id]
        
        if start_date:
            sql += ' AND h.created_at >= ?'
            params.append(start_date.strftime('%Y-%m-%d %H:%M:%S'))
        
        if end_date:
            sql += ' AND h.created_at <= ?'
            params.append(end_date.strftime('%Y-%m-%d %H:%M:%S'))
        
        sql += ' ORDER BY h.created_at DESC, h.total_score DESC'
        
        if limit:
            sql += ' LIMIT ?'
            params.append(limit)
        
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_history_by_resume(self, resume_id, start_date=None, end_date=None, limit=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        sql = '''
            SELECT h.*, j.job_title, j.company, j.location, j.salary,
                   b.batch_type, b.description as batch_description
            FROM match_history h
            JOIN jobs j ON h.job_id = j.job_id
            JOIN match_batches b ON h.batch_id = b.batch_id
            WHERE h.resume_id = ?
        '''
        params = [resume_id]
        
        if start_date:
            sql += ' AND h.created_at >= ?'
            params.append(start_date.strftime('%Y-%m-%d %H:%M:%S'))
        
        if end_date:
            sql += ' AND h.created_at <= ?'
            params.append(end_date.strftime('%Y-%m-%d %H:%M:%S'))
        
        sql += ' ORDER BY h.created_at DESC, h.total_score DESC'
        
        if limit:
            sql += ' LIMIT ?'
            params.append(limit)
        
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        
        conn.close()
        
        return [dict(row) for row in rows]
    
    def get_batch_history(self, batch_id):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM match_batches WHERE batch_id = ?', (batch_id,))
        batch_info = cursor.fetchone()
        
        if not batch_info:
            conn.close()
            return None
        
        cursor.execute('''
            SELECT h.*, j.job_title, r.name
            FROM match_history h
            JOIN jobs j ON h.job_id = j.job_id
            JOIN resumes r ON h.resume_id = r.resume_id
            WHERE h.batch_id = ?
            ORDER BY h.job_id, h.total_score DESC
        ''', (batch_id,))
        history_rows = cursor.fetchall()
        
        conn.close()
        
        return {
            'batch_info': dict(batch_info),
            'matches': [dict(row) for row in history_rows]
        }
    
    def get_all_batches(self, limit=100):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT b.*,
                   (SELECT COUNT(*) FROM match_history h WHERE h.batch_id = b.batch_id) as match_count
            FROM match_batches b
            ORDER BY b.created_at DESC
            LIMIT ?
        ''', (limit,))
        rows = cursor.fetchall()
        
        conn.close()
        
        return [dict(row) for row in rows]
    
    def compare_job_history(self, job_id, start_date, end_date, interval_days=7):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        periods = []
        current_date = end_date
        
        while current_date >= start_date:
            period_end = current_date
            period_start = current_date - timedelta(days=interval_days)
            if period_start < start_date:
                period_start = start_date
            
            periods.append({
                'start': period_start,
                'end': period_end
            })
            
            current_date = period_start - timedelta(days=1)
        
        results = []
        for period in periods:
            cursor.execute('''
                SELECT AVG(total_score) as avg_score,
                       AVG(weighted_score) as avg_weighted_score,
                       COUNT(*) as match_count,
                       SUM(CASE WHEN passed_filter = 1 THEN 1 ELSE 0 END) as passed_count
                FROM match_history
                WHERE job_id = ? AND created_at >= ? AND created_at <= ?
            ''', (job_id, 
                  period['start'].strftime('%Y-%m-%d %H:%M:%S'),
                  period['end'].strftime('%Y-%m-%d %H:%M:%S')))
            
            row = cursor.fetchone()
            
            results.append({
                'period_start': period['start'].strftime('%Y-%m-%d'),
                'period_end': period['end'].strftime('%Y-%m-%d'),
                'avg_score': row['avg_score'] if row['avg_score'] else 0,
                'avg_weighted_score': row['avg_weighted_score'] if row['avg_weighted_score'] else 0,
                'match_count': row['match_count'],
                'passed_count': row['passed_count']
            })
        
        conn.close()
        
        return results
    
    def get_statistics(self, start_date=None, end_date=None):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        sql = '''
            SELECT 
                COUNT(DISTINCT batch_id) as batch_count,
                COUNT(*) as total_matches,
                AVG(total_score) as avg_total_score,
                AVG(weighted_score) as avg_weighted_score,
                MIN(created_at) as earliest_match,
                MAX(created_at) as latest_match
            FROM match_history
            WHERE 1=1
        '''
        params = []
        
        if start_date:
            sql += ' AND created_at >= ?'
            params.append(start_date.strftime('%Y-%m-%d %H:%M:%S'))
        
        if end_date:
            sql += ' AND created_at <= ?'
            params.append(end_date.strftime('%Y-%m-%d %H:%M:%S'))
        
        cursor.execute(sql, params)
        row = cursor.fetchone()
        
        conn.close()
        
        return dict(row)
    
    def delete_old_history(self, days_to_keep=90):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cutoff_date = datetime.now() - timedelta(days=days_to_keep)
        
        cursor.execute('''
            DELETE FROM match_history 
            WHERE created_at < ?
        ''', (cutoff_date.strftime('%Y-%m-%d %H:%M:%S'),))
        
        deleted_count = cursor.rowcount
        
        cursor.execute('''
            DELETE FROM match_batches 
            WHERE batch_id NOT IN (SELECT DISTINCT batch_id FROM match_history)
        ''')
        
        conn.commit()
        conn.close()
        
        return deleted_count


if __name__ == "__main__":
    print("测试历史记录模块:")
    
    history = MatchHistory()
    
    print("\n创建测试批次:")
    batch_id = history.create_batch(
        batch_type='job_match',
        description='测试批次 - 为Python开发岗位匹配简历',
        job_ids=[1],
        resume_ids=[1, 2, 3],
        parameters={'top_n': 10, 'min_score': 0.3}
    )
    print(f"创建批次ID: {batch_id}")
    
    print("\n保存测试匹配结果:")
    test_results = [
        {
            'job_id': 1,
            'resume_id': 1,
            'cosine_score': 0.85,
            'keyword_score': 0.75,
            'total_score': 0.8,
            'weighted_score': 0.85,
            'passed_filter': True,
            'filter_reason': '',
            'weight_config_snapshot': {'keywords': {'Python': 1.5}, 'must_keywords': ['Python']}
        },
        {
            'job_id': 1,
            'resume_id': 2,
            'cosine_score': 0.65,
            'keyword_score': 0.55,
            'total_score': 0.6,
            'weighted_score': 0.55,
            'passed_filter': False,
            'filter_reason': '缺少必须项: 5年经验',
            'weight_config_snapshot': {'keywords': {'Python': 1.5}, 'must_keywords': ['Python']}
        }
    ]
    
    history.save_batch_results(batch_id, test_results)
    print("保存2条匹配记录")
    
    print("\n查询岗位历史记录:")
    job_history = history.get_history_by_job(1, limit=10)
    for record in job_history:
        print(f"  简历ID: {record['resume_id']}, 姓名: {record['name']}")
        print(f"    总分: {record['total_score']:.4f}, 加权分: {record['weighted_score']:.4f}")
        print(f"    是否通过: {'是' if record['passed_filter'] else '否'}")
        print(f"    时间: {record['created_at']}")
    
    print("\n查询所有批次:")
    batches = history.get_all_batches(limit=5)
    for batch in batches:
        print(f"  批次ID: {batch['batch_id']}")
        print(f"    类型: {batch['batch_type']}, 描述: {batch['description']}")
        print(f"    匹配数量: {batch['match_count']}, 创建时间: {batch['created_at']}")
    
    print("\n获取统计信息:")
    stats = history.get_statistics()
    print(f"  批次数量: {stats['batch_count']}")
    print(f"  总匹配记录: {stats['total_matches']}")
    print(f"  平均总分: {stats['avg_total_score']:.4f}")
    print(f"  最早记录: {stats['earliest_match']}")
    print(f"  最新记录: {stats['latest_match']}")
    
    print("\n历史记录模块测试完成!")
