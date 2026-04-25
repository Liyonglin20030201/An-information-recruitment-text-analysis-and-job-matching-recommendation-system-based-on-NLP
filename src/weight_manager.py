import os
import json
import sqlite3
from datetime import datetime


class WeightConfig:
    def __init__(self):
        self.keywords = {}
        self.must_keywords = set()
        self.exclude_keywords = set()
        
    def add_keyword(self, keyword, weight=1.0):
        if not keyword or not keyword.strip():
            return
        keyword = keyword.strip()
        self.keywords[keyword] = float(weight)
    
    def remove_keyword(self, keyword):
        if keyword in self.keywords:
            del self.keywords[keyword]
        self.must_keywords.discard(keyword)
        self.exclude_keywords.discard(keyword)
    
    def set_must(self, keyword, is_must=True):
        if is_must:
            self.must_keywords.add(keyword)
        else:
            self.must_keywords.discard(keyword)
    
    def set_exclude(self, keyword, is_exclude=True):
        if is_exclude:
            self.exclude_keywords.add(keyword)
        else:
            self.exclude_keywords.discard(keyword)
    
    def get_weight(self, keyword):
        return self.keywords.get(keyword, 1.0)
    
    def is_must(self, keyword):
        return keyword in self.must_keywords
    
    def is_exclude(self, keyword):
        return keyword in self.exclude_keywords
    
    def to_dict(self):
        return {
            'keywords': self.keywords.copy(),
            'must_keywords': list(self.must_keywords),
            'exclude_keywords': list(self.exclude_keywords)
        }
    
    @classmethod
    def from_dict(cls, data):
        config = cls()
        if isinstance(data, dict):
            config.keywords = data.get('keywords', {}).copy()
            config.must_keywords = set(data.get('must_keywords', []))
            config.exclude_keywords = set(data.get('exclude_keywords', []))
        return config
    
    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False)
    
    @classmethod
    def from_json(cls, json_str):
        try:
            data = json.loads(json_str)
            return cls.from_dict(data)
        except:
            return cls()


class WeightManager:
    _global_config_cache = {}
    
    def __init__(self, db_path=None):
        if db_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(current_dir)
            db_path = os.path.join(parent_dir, 'data', 'job_matching.db')
        
        self.db_path = db_path
        self._config_cache = self._global_config_cache
        self._ensure_table()
    
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _ensure_table(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute("PRAGMA table_info(jobs)")
        columns = [col['name'] for col in cursor.fetchall()]
        
        if 'weight_config' not in columns:
            cursor.execute('ALTER TABLE jobs ADD COLUMN weight_config TEXT')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS weight_templates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                config TEXT NOT NULL,
                description TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def get_job_config(self, job_id):
        if job_id in self._config_cache:
            return self._config_cache[job_id]
        
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT weight_config FROM jobs WHERE job_id = ?', (job_id,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row and row['weight_config']:
            config = WeightConfig.from_json(row['weight_config'])
        else:
            config = WeightConfig()
        
        self._config_cache[job_id] = config
        return config
    
    def save_job_config(self, job_id, config):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        config_json = config.to_json() if config else None
        
        cursor.execute('''
            UPDATE jobs SET weight_config = ?, updated_at = CURRENT_TIMESTAMP
            WHERE job_id = ?
        ''', (config_json, job_id))
        
        conn.commit()
        conn.close()
        
        self._config_cache[job_id] = config
    
    def update_keyword_weight(self, job_id, keyword, weight):
        config = self.get_job_config(job_id)
        config.add_keyword(keyword, weight)
        self.save_job_config(job_id, config)
    
    def set_must_keyword(self, job_id, keyword, is_must=True):
        config = self.get_job_config(job_id)
        config.set_must(keyword, is_must)
        self.save_job_config(job_id, config)
    
    def set_exclude_keyword(self, job_id, keyword, is_exclude=True):
        config = self.get_job_config(job_id)
        config.set_exclude(keyword, is_exclude)
        self.save_job_config(job_id, config)
    
    def remove_keyword(self, job_id, keyword):
        config = self.get_job_config(job_id)
        config.remove_keyword(keyword)
        self.save_job_config(job_id, config)
    
    def get_all_job_configs(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT job_id, job_title, weight_config FROM jobs')
        rows = cursor.fetchall()
        
        conn.close()
        
        result = {}
        for row in rows:
            config = WeightConfig.from_json(row['weight_config']) if row['weight_config'] else WeightConfig()
            result[row['job_id']] = {
                'job_title': row['job_title'],
                'config': config
            }
        
        return result
    
    def save_template(self, name, config, description=''):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        config_json = config.to_json()
        
        cursor.execute('''
            INSERT OR REPLACE INTO weight_templates (name, config, description, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ''', (name, config_json, description))
        
        conn.commit()
        conn.close()
    
    def load_template(self, name):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT config FROM weight_templates WHERE name = ?', (name,))
        row = cursor.fetchone()
        
        conn.close()
        
        if row:
            return WeightConfig.from_json(row['config'])
        
        return None
    
    def get_all_templates(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('SELECT name, description, created_at, updated_at FROM weight_templates')
        rows = cursor.fetchall()
        
        conn.close()
        
        return [dict(row) for row in rows]
    
    def delete_template(self, name):
        conn = self._get_connection()
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM weight_templates WHERE name = ?', (name,))
        
        conn.commit()
        conn.close()
    
    def apply_template_to_job(self, job_id, template_name):
        config = self.load_template(template_name)
        if config:
            self.save_job_config(job_id, config)
            return True
        return False


class WeightedKeywordMatcher:
    def __init__(self, weight_manager=None):
        self.weight_manager = weight_manager if weight_manager else WeightManager()
    
    def check_must_keywords(self, job_id, resume_text):
        config = self.weight_manager.get_job_config(job_id)
        
        if not config.must_keywords:
            return True, []
        
        missing_keywords = []
        resume_text_lower = resume_text.lower()
        
        for keyword in config.must_keywords:
            if keyword.lower() not in resume_text_lower:
                missing_keywords.append(keyword)
        
        return len(missing_keywords) == 0, missing_keywords
    
    def check_exclude_keywords(self, job_id, resume_text):
        config = self.weight_manager.get_job_config(job_id)
        
        if not config.exclude_keywords:
            return False, []
        
        found_excludes = []
        resume_text_lower = resume_text.lower()
        
        for keyword in config.exclude_keywords:
            if keyword.lower() in resume_text_lower:
                found_excludes.append(keyword)
        
        return len(found_excludes) > 0, found_excludes
    
    def calculate_weighted_score(self, job_id, resume_text, base_score=0.0):
        config = self.weight_manager.get_job_config(job_id)
        
        if not config.keywords:
            return base_score
        
        resume_text_lower = resume_text.lower()
        weighted_bonus = 0.0
        matched_keywords = []
        
        for keyword, weight in config.keywords.items():
            if keyword.lower() in resume_text_lower:
                bonus = (weight - 1.0) * 0.1
                weighted_bonus += bonus
                matched_keywords.append({
                    'keyword': keyword,
                    'weight': weight,
                    'bonus': bonus
                })
        
        final_score = base_score + weighted_bonus
        final_score = max(0.0, min(1.0, final_score))
        
        return final_score, matched_keywords
    
    def filter_and_score(self, job_id, resume_text, base_score=0.0):
        result = {
            'passed': True,
            'missing_must': [],
            'found_exclude': [],
            'base_score': base_score,
            'weighted_score': base_score,
            'matched_keywords': []
        }
        
        has_exclude, found_excludes = self.check_exclude_keywords(job_id, resume_text)
        if has_exclude:
            result['passed'] = False
            result['found_exclude'] = found_excludes
            result['weighted_score'] = 0.0
            return result
        
        has_must, missing_must = self.check_must_keywords(job_id, resume_text)
        if not has_must:
            result['passed'] = False
            result['missing_must'] = missing_must
            result['weighted_score'] = 0.0
            return result
        
        weighted_score, matched_keywords = self.calculate_weighted_score(
            job_id, resume_text, base_score
        )
        result['weighted_score'] = weighted_score
        result['matched_keywords'] = matched_keywords
        
        return result


if __name__ == "__main__":
    print("测试权重管理功能:")
    
    manager = WeightManager()
    
    print("\n创建测试配置:")
    config = WeightConfig()
    config.add_keyword("Python", 1.5)
    config.add_keyword("Django", 1.3)
    config.add_keyword("Flask", 1.2)
    config.add_keyword("5年经验", 2.0)
    config.set_must("Python")
    config.set_must("3年以上")
    config.set_exclude("应届生")
    
    print(f"配置字典: {config.to_dict()}")
    print(f"配置JSON: {config.to_json()}")
    
    print("\n测试权重匹配器:")
    matcher = WeightedKeywordMatcher(manager)
    
    test_resume = """
    熟练掌握Python语言，熟悉Django和Flask框架，有5年以上的Web开发经验。
    熟悉MySQL数据库，了解Redis缓存。
    """
    
    print(f"简历文本: {test_resume[:100]}...")
    
    print("\n假设job_id=1的配置:")
    test_config = WeightConfig()
    test_config.add_keyword("Python", 1.5)
    test_config.add_keyword("Django", 1.3)
    test_config.add_keyword("5年", 2.0)
    test_config.set_must("Python")
    
    manager.save_job_config(1, test_config)
    
    loaded_config = manager.get_job_config(1)
    print(f"加载的配置: {loaded_config.to_dict()}")
    
    result = matcher.filter_and_score(1, test_resume, base_score=0.7)
    print(f"\n匹配结果:")
    print(f"  是否通过: {result['passed']}")
    print(f"  缺少的必须项: {result['missing_must']}")
    print(f"  找到的排除项: {result['found_exclude']}")
    print(f"  基础分数: {result['base_score']:.4f}")
    print(f"  加权分数: {result['weighted_score']:.4f}")
    print(f"  匹配的关键词: {result['matched_keywords']}")
    
    print("\n测试保存模板:")
    manager.save_template("Python开发通用配置", test_config, "适用于Python后端开发岗位")
    
    templates = manager.get_all_templates()
    print(f"可用模板: {templates}")
    
    print("\n权重管理模块测试完成!")
