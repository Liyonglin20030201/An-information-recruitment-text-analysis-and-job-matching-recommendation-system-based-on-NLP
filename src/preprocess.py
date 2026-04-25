import re
import jieba
import os
import pandas as pd


class TextPreprocessor:
    def __init__(self, stopwords_path=None):
        if stopwords_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(current_dir)
            stopwords_path = os.path.join(parent_dir, 'data', 'stopwords.txt')
        
        self.stopwords = self._load_stopwords(stopwords_path)
        jieba.initialize()
    
    def _load_stopwords(self, stopwords_path):
        stopwords = set()
        if not os.path.exists(stopwords_path):
            raise FileNotFoundError(f"停用词表文件不存在: {stopwords_path}")
        try:
            with open(stopwords_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        stopwords.add(line)
        except Exception as e:
            raise RuntimeError(f"加载停用词表失败: {e}") from e
        if not stopwords:
            raise ValueError("停用词表为空，请检查文件内容")
        return stopwords
    
    def clean_text(self, text):
        if not isinstance(text, str) or pd.isna(text):
            return ""
        
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'[a-zA-Z]+', lambda m: m.group().lower(), text)
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def tokenize(self, text):
        tokens = jieba.cut(text, cut_all=False)
        return [token for token in tokens if token.strip()]
    
    def remove_stopwords(self, tokens):
        return [token for token in tokens if token not in self.stopwords and token.strip()]
    
    def preprocess(self, text):
        cleaned_text = self.clean_text(text)
        tokens = self.tokenize(cleaned_text)
        filtered_tokens = self.remove_stopwords(tokens)
        return filtered_tokens
    
    def preprocess_text(self, text):
        tokens = self.preprocess(text)
        return ' '.join(tokens)
    
    def preprocess_dataframe(self, df, columns):
        result_df = df.copy()
        for column in columns:
            if column in result_df.columns:
                result_df[f'{column}_processed'] = result_df[column].apply(self.preprocess_text)
        return result_df


def load_jobs_data(file_path=None):
    if file_path is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)
        file_path = os.path.join(parent_dir, 'data', 'jobs.csv')
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"招聘数据文件不存在: {file_path}")
    
    df = pd.read_csv(file_path, encoding='utf-8')
    return df


def load_resumes_data(file_path=None):
    if file_path is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(current_dir)
        file_path = os.path.join(parent_dir, 'data', 'resumes.csv')
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"简历数据文件不存在: {file_path}")
    
    df = pd.read_csv(file_path, encoding='utf-8')
    return df


if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    
    print("测试文本预处理功能:")
    test_text = "我是一名高级Python开发工程师，熟悉Django和Flask框架，有3年以上的开发经验。"
    print(f"原始文本: {test_text}")
    tokens = preprocessor.preprocess(test_text)
    print(f"处理后的分词: {tokens}")
    processed_text = preprocessor.preprocess_text(test_text)
    print(f"处理后的文本: {processed_text}")
    
    print("\n测试数据加载和预处理:")
    try:
        jobs_df = load_jobs_data()
        print(f"招聘数据列: {jobs_df.columns.tolist()}")
        print(f"招聘数据行数: {len(jobs_df)}")
        
        jobs_processed = preprocessor.preprocess_dataframe(
            jobs_df, 
            ['requirements', 'description']
        )
        print(f"处理后的数据列: {jobs_processed.columns.tolist()}")
        
        print("\n示例招聘数据处理结果:")
        if len(jobs_processed) > 0:
            print(f"职位: {jobs_processed.iloc[0]['job_title']}")
            print(f"原始要求: {jobs_processed.iloc[0]['requirements'][:100]}...")
            print(f"处理后要求: {jobs_processed.iloc[0]['requirements_processed'][:100]}...")
        
        resumes_df = load_resumes_data()
        print(f"\n简历数据列: {resumes_df.columns.tolist()}")
        print(f"简历数据行数: {len(resumes_df)}")
        
    except Exception as e:
        print(f"错误: {e}")
