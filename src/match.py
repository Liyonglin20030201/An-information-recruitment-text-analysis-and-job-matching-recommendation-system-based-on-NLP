import numpy as np
import pandas as pd
import re
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict


class SimilarityCalculator:
    @staticmethod
    def cosine_similarity_single(vec1, vec2):
        vec1 = np.array(vec1).reshape(1, -1)
        vec2 = np.array(vec2).reshape(1, -1)
        
        similarity = cosine_similarity(vec1, vec2)[0][0]
        return max(0, min(1, similarity))
    
    @staticmethod
    def cosine_similarity_matrix(vectors):
        vectors = np.array(vectors)
        return cosine_similarity(vectors)
    
    @staticmethod
    def cosine_similarity_between_two_sets(vectors1, vectors2):
        vectors1 = np.array(vectors1)
        vectors2 = np.array(vectors2)
        return cosine_similarity(vectors1, vectors2)


class KeywordMatcher:
    def __init__(self):
        self.must_keywords_patterns = [
            r'必须\s+([^，。；,!?]+)',
            r'必需\s+([^，。；,!?]+)',
            r'要求\s+([^，。；,!?]+)',
            r'需\s+([^，。；,!?]+)',
            r'要\s+([^，。；,!?]+)'
        ]
        self.prefer_keywords_patterns = [
            r'优先\s+([^，。；,!?]+)',
            r'最好\s+([^，。；,!?]+)',
            r'更佳\s+([^，。；,!?]+)',
            r'加分\s+([^，。；,!?]+)',
            r'有\s+([^，。；,!?]+)\s+经验优先'
        ]
        
        self.must_weight = 0.3
        self.prefer_weight = 0.15
        self.base_weight = 0.55
    
    def extract_keywords(self, text, patterns):
        keywords = set()
        for pattern in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if match.strip():
                    keywords.add(match.strip())
        return keywords
    
    def extract_must_keywords(self, job_requirements):
        return self.extract_keywords(job_requirements, self.must_keywords_patterns)
    
    def extract_prefer_keywords(self, job_requirements):
        return self.extract_keywords(job_requirements, self.prefer_keywords_patterns)
    
    def count_keyword_matches(self, keywords, resume_text):
        if not keywords or not resume_text:
            return 0
        
        match_count = 0
        resume_text_lower = resume_text.lower()
        
        for keyword in keywords:
            keyword_lower = keyword.lower()
            if keyword_lower in resume_text_lower:
                match_count += 1
        
        return match_count
    
    def calculate_keyword_score(self, job_requirements, resume_text):
        if not job_requirements or not resume_text:
            return 0.0
        
        must_keywords = self.extract_must_keywords(job_requirements)
        prefer_keywords = self.extract_prefer_keywords(job_requirements)
        
        must_match_count = self.count_keyword_matches(must_keywords, resume_text)
        prefer_match_count = self.count_keyword_matches(prefer_keywords, resume_text)
        
        must_score = 0.0
        if must_keywords:
            must_score = must_match_count / len(must_keywords)
        
        prefer_score = 0.0
        if prefer_keywords:
            prefer_score = prefer_match_count / len(prefer_keywords)
        
        total_keyword_score = (must_score * self.must_weight) + (prefer_score * self.prefer_weight)
        
        return total_keyword_score
    
    def set_weights(self, must_weight, prefer_weight, base_weight=None):
        total = must_weight + prefer_weight
        if base_weight is None:
            base_weight = 1.0 - total
        
        if abs(must_weight + prefer_weight + base_weight - 1.0) > 0.001:
            total_weights = must_weight + prefer_weight + base_weight
            must_weight = must_weight / total_weights
            prefer_weight = prefer_weight / total_weights
            base_weight = base_weight / total_weights
        
        self.must_weight = must_weight
        self.prefer_weight = prefer_weight
        self.base_weight = base_weight


class JobMatcher:
    def __init__(self):
        self.similarity_calculator = SimilarityCalculator()
        self.keyword_matcher = KeywordMatcher()
    
    def calculate_match_score(self, job_vector, resume_vector, job_requirements, resume_text, 
                              cosine_weight=0.5, keyword_weight=0.5):
        cosine_score = self.similarity_calculator.cosine_similarity_single(job_vector, resume_vector)
        keyword_score = self.keyword_matcher.calculate_keyword_score(job_requirements, resume_text)
        
        total_score = (cosine_score * cosine_weight) + (keyword_score * keyword_weight)
        
        return {
            'cosine_score': cosine_score,
            'keyword_score': keyword_score,
            'total_score': total_score
        }
    
    def match_resume_to_jobs(self, resume_vector, resume_text, job_vectors, job_requirements_list, 
                              job_ids=None, top_n=None, cosine_weight=0.5, keyword_weight=0.5):
        if job_ids is None:
            job_ids = list(range(len(job_vectors)))
        
        if len(job_vectors) != len(job_requirements_list):
            raise ValueError("岗位向量列表和岗位要求列表长度不一致")
        
        if len(job_vectors) != len(job_ids):
            raise ValueError("岗位向量列表和岗位ID列表长度不一致")
        
        matches = []
        for i, (job_vec, job_req, job_id) in enumerate(zip(job_vectors, job_requirements_list, job_ids)):
            scores = self.calculate_match_score(
                job_vec, resume_vector, job_req, resume_text,
                cosine_weight, keyword_weight
            )
            matches.append({
                'job_id': job_id,
                'cosine_score': scores['cosine_score'],
                'keyword_score': scores['keyword_score'],
                'total_score': scores['total_score']
            })
        
        matches.sort(key=lambda x: x['total_score'], reverse=True)
        
        if top_n is not None and top_n > 0:
            matches = matches[:top_n]
        
        return matches
    
    def match_job_to_resumes(self, job_vector, job_requirements, resume_vectors, resume_texts_list,
                              resume_ids=None, top_n=None, cosine_weight=0.5, keyword_weight=0.5):
        if resume_ids is None:
            resume_ids = list(range(len(resume_vectors)))
        
        if len(resume_vectors) != len(resume_texts_list):
            raise ValueError("简历向量列表和简历文本列表长度不一致")
        
        if len(resume_vectors) != len(resume_ids):
            raise ValueError("简历向量列表和简历ID列表长度不一致")
        
        matches = []
        for i, (resume_vec, resume_text, resume_id) in enumerate(zip(resume_vectors, resume_texts_list, resume_ids)):
            scores = self.calculate_match_score(
                job_vector, resume_vec, job_requirements, resume_text,
                cosine_weight, keyword_weight
            )
            matches.append({
                'resume_id': resume_id,
                'cosine_score': scores['cosine_score'],
                'keyword_score': scores['keyword_score'],
                'total_score': scores['total_score']
            })
        
        matches.sort(key=lambda x: x['total_score'], reverse=True)
        
        if top_n is not None and top_n > 0:
            matches = matches[:top_n]
        
        return matches
    
    def batch_match(self, job_vectors, job_requirements_list, job_ids,
                    resume_vectors, resume_texts_list, resume_ids,
                    top_n=None, cosine_weight=0.5, keyword_weight=0.5):
        all_matches = defaultdict(list)
        
        for i, (job_vec, job_req, job_id) in enumerate(zip(job_vectors, job_requirements_list, job_ids)):
            matches = self.match_job_to_resumes(
                job_vec, job_req, resume_vectors, resume_texts_list,
                resume_ids, top_n, cosine_weight, keyword_weight
            )
            all_matches[job_id] = matches
        
        return dict(all_matches)


if __name__ == "__main__":
    import os
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.insert(0, parent_dir)
    
    from src.preprocess import TextPreprocessor, load_jobs_data, load_resumes_data
    from src.feature_extract import CombinedFeatureExtractor
    
    print("测试匹配模块功能:")
    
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
        
        print("\n准备特征向量...")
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
        
        print(f"岗位向量形状: {job_vectors.shape}")
        print(f"简历向量形状: {resume_vectors.shape}")
        
        print("\n测试关键词匹配:")
        sample_job_req = jobs_df.iloc[0]['requirements']
        sample_resume_text = resume_texts[0]
        
        print(f"岗位要求: {sample_job_req[:200]}...")
        print(f"简历文本: {sample_resume_text[:200]}...")
        
        keyword_score = matcher.keyword_matcher.calculate_keyword_score(
            sample_job_req, sample_resume_text
        )
        print(f"关键词匹配得分: {keyword_score:.4f}")
        
        must_keywords = matcher.keyword_matcher.extract_must_keywords(sample_job_req)
        prefer_keywords = matcher.keyword_matcher.extract_prefer_keywords(sample_job_req)
        print(f"提取的必须关键词: {must_keywords}")
        print(f"提取的优先关键词: {prefer_keywords}")
        
        print("\n测试简历到岗位匹配:")
        sample_resume_vec = resume_vectors[0]
        sample_resume_id = resumes_df.iloc[0]['resume_id']
        
        job_ids = jobs_df['job_id'].tolist()
        job_requirements = jobs_df['requirements'].tolist()
        
        matches = matcher.match_resume_to_jobs(
            sample_resume_vec, sample_resume_text,
            job_vectors, job_requirements,
            job_ids, top_n=3
        )
        
        print(f"简历ID {sample_resume_id} 匹配的前3个岗位:")
        for match in matches:
            job_info = jobs_df[jobs_df['job_id'] == match['job_id']].iloc[0]
            print(f"  岗位ID: {match['job_id']}, 职位: {job_info['job_title']}")
            print(f"    余弦相似度: {match['cosine_score']:.4f}")
            print(f"    关键词得分: {match['keyword_score']:.4f}")
            print(f"    总分: {match['total_score']:.4f}")
        
        print("\n测试岗位到简历匹配:")
        sample_job_vec = job_vectors[0]
        sample_job_id = jobs_df.iloc[0]['job_id']
        sample_job_req = jobs_df.iloc[0]['requirements']
        
        resume_ids = resumes_df['resume_id'].tolist()
        
        resume_matches = matcher.match_job_to_resumes(
            sample_job_vec, sample_job_req,
            resume_vectors, resume_texts,
            resume_ids, top_n=3
        )
        
        job_title = jobs_df[jobs_df['job_id'] == sample_job_id].iloc[0]['job_title']
        print(f"岗位 {job_title} (ID: {sample_job_id}) 匹配的前3份简历:")
        for match in resume_matches:
            resume_info = resumes_df[resumes_df['resume_id'] == match['resume_id']].iloc[0]
            print(f"  简历ID: {match['resume_id']}, 姓名: {resume_info['name']}")
            print(f"    余弦相似度: {match['cosine_score']:.4f}")
            print(f"    关键词得分: {match['keyword_score']:.4f}")
            print(f"    总分: {match['total_score']:.4f}")
        
        print("\n匹配模块测试完成!")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
