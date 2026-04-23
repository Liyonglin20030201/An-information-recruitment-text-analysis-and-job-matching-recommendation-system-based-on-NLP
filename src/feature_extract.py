import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from gensim.models import Word2Vec
from gensim.models.keyedvectors import KeyedVectors
import pickle


class TFIDFExtractor:
    def __init__(self, max_features=10000, ngram_range=(1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
        self.feature_names = None
    
    def fit(self, texts):
        if not isinstance(texts, list) or len(texts) == 0:
            raise ValueError("输入的文本列表不能为空")
        
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            token_pattern=r'(?u)\b\w+\b'
        )
        
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        return tfidf_matrix
    
    def transform(self, texts):
        if self.vectorizer is None:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        return self.vectorizer.transform(texts)
    
    def fit_transform(self, texts):
        return self.fit(texts)
    
    def get_feature_names(self):
        return self.feature_names
    
    def save(self, file_path):
        with open(file_path, 'wb') as f:
            pickle.dump({
                'vectorizer': self.vectorizer,
                'feature_names': self.feature_names,
                'max_features': self.max_features,
                'ngram_range': self.ngram_range
            }, f)
    
    def load(self, file_path):
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
            self.vectorizer = data['vectorizer']
            self.feature_names = data['feature_names']
            self.max_features = data['max_features']
            self.ngram_range = data['ngram_range']


class Word2VecExtractor:
    def __init__(self, vector_size=100, window=5, min_count=1, workers=4):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.model = None
        self.pretrained_model = None
    
    def train(self, tokenized_texts, epochs=10):
        if not isinstance(tokenized_texts, list) or len(tokenized_texts) == 0:
            raise ValueError("输入的分词文本列表不能为空")
        
        self.model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            epochs=epochs
        )
        
        return self.model
    
    def load_pretrained(self, model_path, binary=False):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"预训练模型文件不存在: {model_path}")
        
        try:
            if binary:
                self.pretrained_model = KeyedVectors.load_word2vec_format(model_path, binary=binary)
            else:
                try:
                    self.pretrained_model = KeyedVectors.load_word2vec_format(model_path, binary=False)
                except:
                    self.pretrained_model = KeyedVectors.load(model_path)
        except Exception as e:
            raise ValueError(f"加载预训练模型失败: {e}")
        
        self.vector_size = self.pretrained_model.vector_size
        return self.pretrained_model
    
    def get_word_vector(self, word):
        if self.pretrained_model is not None:
            if word in self.pretrained_model:
                return self.pretrained_model[word]
        elif self.model is not None:
            if word in self.model.wv:
                return self.model.wv[word]
        return None
    
    def get_sentence_vector(self, tokens, method='average'):
        if not tokens:
            return np.zeros(self.vector_size)
        
        vectors = []
        for token in tokens:
            vector = self.get_word_vector(token)
            if vector is not None:
                vectors.append(vector)
        
        if not vectors:
            return np.zeros(self.vector_size)
        
        vectors = np.array(vectors)
        
        if method == 'average':
            return np.mean(vectors, axis=0)
        elif method == 'sum':
            return np.sum(vectors, axis=0)
        elif method == 'max':
            return np.max(vectors, axis=0)
        else:
            return np.mean(vectors, axis=0)
    
    def transform(self, tokenized_texts, method='average'):
        vectors = []
        for tokens in tokenized_texts:
            vector = self.get_sentence_vector(tokens, method)
            vectors.append(vector)
        return np.array(vectors)
    
    def save(self, file_path):
        if self.model is not None:
            self.model.save(file_path)
        else:
            raise ValueError("没有可保存的模型")
    
    def load(self, file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"模型文件不存在: {file_path}")
        
        self.model = Word2Vec.load(file_path)
        self.vector_size = self.model.vector_size
        return self.model


class CombinedFeatureExtractor:
    def __init__(self, tfidf_max_features=10000, word2vec_size=100):
        self.tfidf_extractor = TFIDFExtractor(max_features=tfidf_max_features)
        self.word2vec_extractor = Word2VecExtractor(vector_size=word2vec_size)
        self.word2vec_size = word2vec_size
        self.pca = None
        self.tfidf_weight = 0.5
        self.word2vec_weight = 0.5
    
    def fit(self, texts, tokenized_texts=None):
        if tokenized_texts is None:
            tokenized_texts = [text.split() for text in texts]
        
        tfidf_matrix = self.tfidf_extractor.fit(texts)
        self.word2vec_extractor.train(tokenized_texts)
        
        tfidf_vectors = tfidf_matrix.toarray()
        n_samples = tfidf_vectors.shape[0]
        n_features = tfidf_vectors.shape[1]
        
        pca_components = min(self.word2vec_size, n_samples - 1, n_features)
        if pca_components < self.word2vec_size:
            print(f"警告: 样本数量 {n_samples} 或特征数量 {n_features} 不足，PCA 将使用 {pca_components} 维而不是 {self.word2vec_size} 维")
        
        self.pca = PCA(n_components=pca_components)
        self.pca.fit(tfidf_vectors)
        
        explained_var = sum(self.pca.explained_variance_ratio_)
        print(f"PCA 降维到 {pca_components} 维，累计解释方差比例: {explained_var:.4f}")
        
        return tfidf_matrix
    
    def transform(self, texts, tokenized_texts=None):
        if tokenized_texts is None:
            tokenized_texts = [text.split() for text in texts]
        
        if self.pca is None:
            raise ValueError("模型尚未训练，请先调用fit方法")
        
        tfidf_vectors = self.tfidf_extractor.transform(texts).toarray()
        word2vec_vectors = self.word2vec_extractor.transform(tokenized_texts)
        
        tfidf_reduced = self.pca.transform(tfidf_vectors)
        
        pca_dim = tfidf_reduced.shape[1]
        word2vec_dim = word2vec_vectors.shape[1]
        
        if pca_dim != word2vec_dim:
            print(f"警告: PCA降维后的维度 ({pca_dim}) 与 Word2Vec 维度 ({word2vec_dim}) 不一致")
            min_dim = min(pca_dim, word2vec_dim)
            tfidf_reduced = tfidf_reduced[:, :min_dim]
            word2vec_vectors = word2vec_vectors[:, :min_dim]
        
        combined_vectors = (
            self.tfidf_weight * tfidf_reduced + 
            self.word2vec_weight * word2vec_vectors
        )
        
        return combined_vectors
    
    def fit_transform(self, texts, tokenized_texts=None):
        self.fit(texts, tokenized_texts)
        return self.transform(texts, tokenized_texts)
    
    def set_weights(self, tfidf_weight, word2vec_weight):
        if tfidf_weight + word2vec_weight != 1.0:
            total = tfidf_weight + word2vec_weight
            tfidf_weight = tfidf_weight / total
            word2vec_weight = word2vec_weight / total
        
        self.tfidf_weight = tfidf_weight
        self.word2vec_weight = word2vec_weight


if __name__ == "__main__":
    import sys
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.insert(0, parent_dir)
    
    from src.preprocess import TextPreprocessor, load_jobs_data, load_resumes_data
    
    print("测试特征提取功能:")
    
    preprocessor = TextPreprocessor()
    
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
        
        print("\n测试TF-IDF特征提取:")
        tfidf_extractor = TFIDFExtractor(max_features=100)
        job_texts = jobs_processed['requirements_processed'].tolist()
        tfidf_matrix = tfidf_extractor.fit_transform(job_texts)
        print(f"TF-IDF矩阵形状: {tfidf_matrix.shape}")
        print(f"TF-IDF特征数量: {len(tfidf_extractor.get_feature_names())}")
        
        print("\n测试Word2Vec特征提取:")
        job_tokens = [text.split() for text in job_texts]
        word2vec_extractor = Word2VecExtractor(vector_size=50)
        word2vec_extractor.train(job_tokens, epochs=5)
        
        sample_tokens = job_tokens[0]
        sample_vector = word2vec_extractor.get_sentence_vector(sample_tokens)
        print(f"单句向量形状: {sample_vector.shape}")
        print(f"单句向量前10个元素: {sample_vector[:10]}")
        
        word2vec_vectors = word2vec_extractor.transform(job_tokens)
        print(f"Word2Vec矩阵形状: {word2vec_vectors.shape}")
        
        print("\n测试组合特征提取:")
        combined_extractor = CombinedFeatureExtractor(
            tfidf_max_features=100, 
            word2vec_size=50
        )
        combined_vectors = combined_extractor.fit_transform(job_texts, job_tokens)
        print(f"组合特征矩阵形状: {combined_vectors.shape}")
        
        print("\n特征提取模块测试完成!")
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
