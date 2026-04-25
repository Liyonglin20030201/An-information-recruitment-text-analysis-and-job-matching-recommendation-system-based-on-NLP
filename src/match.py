import numpy as np
import pandas as pd
import re
import jieba
import jieba.posseg as pseg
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
    NOUN_TAGS = {'n', 'nr', 'ns', 'nt', 'nz', 'nl', 'ng', 'nw', 'nx'}
    VERB_TAGS = {'v', 'vd', 'vn', 'vg', 'vi', 'vq', 'vx'}
    ADJ_TAGS = {'a', 'ad', 'an', 'ag', 'al'}
    
    def __init__(self):
        self.noun_weight = 0.4
        self.verb_weight = 0.35
        self.adj_weight = 0.25
        self.min_keyword_length = 2
    
    def extract_pos_keywords(self, text):
        if not text or not isinstance(text, str):
            return {'nouns': set(), 'verbs': set(), 'adjectives': set()}
        
        nouns = set()
        verbs = set()
        adjectives = set()
        
        words = pseg.cut(text)
        
        for word, flag in words:
            word_stripped = word.strip()
            if not word_stripped or len(word_stripped) < self.min_keyword_length:
                continue
            
            if flag in self.NOUN_TAGS:
                nouns.add(word_stripped)
            elif flag in self.VERB_TAGS:
                verbs.add(word_stripped)
            elif flag in self.ADJ_TAGS:
                adjectives.add(word_stripped)
        
        return {
            'nouns': nouns,
            'verbs': verbs,
            'adjectives': adjectives
        }
    
    def calculate_jaccard_similarity(self, set1, set2):
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    def calculate_overlap_ratio(self, set1, set2):
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        return intersection / len(set1) if len(set1) > 0 else 0.0
    
    def extract_all_keywords(self, text):
        pos_keywords = self.extract_pos_keywords(text)
        all_keywords = set()
        all_keywords.update(pos_keywords['nouns'])
        all_keywords.update(pos_keywords['verbs'])
        all_keywords.update(pos_keywords['adjectives'])
        return all_keywords
    
    def calculate_keyword_score(self, job_requirements, resume_text):
        if not job_requirements or not resume_text:
            return 0.0
        
        job_keywords = self.extract_pos_keywords(job_requirements)
        resume_keywords = self.extract_pos_keywords(resume_text)
        
        job_nouns = job_keywords['nouns']
        job_verbs = job_keywords['verbs']
        job_adjectives = job_keywords['adjectives']
        
        resume_nouns = resume_keywords['nouns']
        resume_verbs = resume_keywords['verbs']
        resume_adjectives = resume_keywords['adjectives']
        
        print(f"岗位关键词 - 名词: {job_nouns}, 动词: {job_verbs}, 形容词: {job_adjectives}")
        print(f"简历关键词 - 名词: {resume_nouns}, 动词: {resume_verbs}, 形容词: {resume_adjectives}")
        
        noun_score = self.calculate_overlap_ratio(job_nouns, resume_nouns)
        verb_score = self.calculate_overlap_ratio(job_verbs, resume_verbs)
        adj_score = self.calculate_overlap_ratio(job_adjectives, resume_adjectives)
        
        print(f"名词匹配得分: {noun_score:.4f}, 动词匹配得分: {verb_score:.4f}, 形容词匹配得分: {adj_score:.4f}")
        
        total_keyword_score = (
            noun_score * self.noun_weight +
            verb_score * self.verb_weight +
            adj_score * self.adj_weight
        )
        
        return total_keyword_score
    
    def set_weights(self, noun_weight=0.4, verb_weight=0.35, adj_weight=0.25):
        total = noun_weight + verb_weight + adj_weight
        if abs(total - 1.0) > 0.001:
            noun_weight = noun_weight / total
            verb_weight = verb_weight / total
            adj_weight = adj_weight / total
        
        self.noun_weight = noun_weight
        self.verb_weight = verb_weight
        self.adj_weight = adj_weight
    
    def get_keyword_intersection(self, job_requirements, resume_text):
        job_keywords = self.extract_all_keywords(job_requirements)
        resume_keywords = self.extract_all_keywords(resume_text)
        
        return {
            'intersection': job_keywords & resume_keywords,
            'job_keywords': job_keywords,
            'resume_keywords': resume_keywords
        }


class JobMatcher:
    def __init__(self, weighted_matcher=None):
        self.similarity_calculator = SimilarityCalculator()
        self.keyword_matcher = KeywordMatcher()
        self.weighted_matcher = weighted_matcher
    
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
                              resume_ids=None, top_n=None, cosine_weight=0.5, keyword_weight=0.5, job_id=None):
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
            
            match_result = {
                'resume_id': resume_id,
                'cosine_score': scores['cosine_score'],
                'keyword_score': scores['keyword_score'],
                'total_score': scores['total_score'],
                'weighted_score': scores['total_score'],
                'passed_filter': True,
                'missing_must': [],
                'found_exclude': [],
                'matched_keywords': []
            }
            
            if self.weighted_matcher is not None and job_id is not None:
                filter_result = self.weighted_matcher.filter_and_score(
                    job_id, resume_text, base_score=scores['total_score']
                )
                
                match_result['weighted_score'] = filter_result['weighted_score']
                match_result['total_score'] = filter_result['weighted_score']
                match_result['passed_filter'] = filter_result['passed']
                match_result['missing_must'] = filter_result['missing_must']
                match_result['found_exclude'] = filter_result['found_exclude']
                match_result['matched_keywords'] = filter_result['matched_keywords']
            
            matches.append(match_result)
        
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
                resume_ids, top_n, cosine_weight, keyword_weight, job_id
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
