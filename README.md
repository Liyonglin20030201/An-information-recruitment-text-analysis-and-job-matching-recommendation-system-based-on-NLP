# 基于NLP的招聘信息文本分析与岗位匹配推荐系统

## 项目简介

本项目是一个基于自然语言处理（NLP）技术的招聘信息文本分析与岗位匹配推荐系统。该系统能够自动分析简历和招聘信息的文本内容，通过特征提取和相似度计算，为简历推荐最合适的岗位，为岗位推荐最合适的简历。

## 核心功能

### 1. 文本清洗与预处理模块
- 去除无关字符和HTML标签
- 使用jieba进行中文分词
- 去除停用词（包含自定义停用词表）
- 文本规范化处理

### 2. 特征提取模块
- **TF-IDF特征提取**：使用scikit-learn的TF-IDF向量化器
- **Word2Vec特征提取**：使用gensim训练词向量或加载预训练模型
- **组合特征提取**：支持TF-IDF与Word2Vec的特征组合

### 3. 相似度计算与匹配模块
- **余弦相似度计算**：计算简历向量与岗位向量的余弦相似度
- **关键词匹配加权**：
  - 识别岗位要求中的"必须"、"必需"、"要求"等关键词
  - 识别岗位要求中的"优先"、"最好"、"加分"等关键词
  - 对匹配到的关键词进行加权评分
- **综合评分**：结合余弦相似度和关键词匹配得分

### 4. 推荐输出模块
- **SQLite数据库**：持久化存储岗位、简历和匹配结果
- **智能推荐**：
  - 为简历推荐最合适的岗位
  - 为岗位推荐最合适的简历
- **Flask Web界面**：提供友好的Web界面展示匹配结果
- **API接口**：提供RESTful API接口供外部调用

## 技术栈

- **编程语言**：Python 3.9+
- **数据处理**：pandas、numpy
- **中文分词**：jieba
- **词向量**：gensim（Word2Vec）
- **特征提取**：scikit-learn（TF-IDF）
- **Web框架**：Flask
- **数据库**：SQLite
- **前端框架**：Bootstrap 5

## 项目结构

```
.
├── app.py                    # Flask应用主入口
├── requirements.txt          # 项目依赖库
├── README.md                # 项目说明文档
├── .gitignore               # Git忽略文件
├── data/                    # 数据目录
│   ├── stopwords.txt       # 中文停用词表
│   ├── jobs.csv            # 招聘信息数据
│   ├── resumes.csv         # 简历数据
│   └── job_matching.db     # SQLite数据库（运行时生成）
├── src/                     # 源代码目录
│   ├── preprocess.py       # 文本清洗与预处理模块
│   ├── feature_extract.py  # 特征提取模块
│   ├── match.py            # 相似度计算与匹配模块
│   └── recommend.py        # 推荐输出模块
└── templates/              # HTML模板目录（运行时生成）
    ├── base.html          # 基础模板
    ├── index.html         # 首页
    ├── jobs.html          # 岗位列表页
    ├── job_detail.html    # 岗位详情页
    ├── resumes.html       # 简历列表页
    ├── resume_detail.html # 简历详情页
    ├── match.html         # 智能匹配页
    └── error.html         # 错误页面
```

## 安装与运行

### 1. 环境要求

- Python 3.9 或更高版本
- pip 包管理器

### 2. 安装依赖

```bash
# 克隆项目到本地
cd An-information-recruitment-text-analysis-and-job-matching-recommendation-system-based-on-NLP

# 安装依赖库
pip install -r requirements.txt
```

### 3. 运行系统

```bash
# 启动Flask应用
python app.py
```

系统启动后，会自动：
1. 创建HTML模板文件
2. 初始化数据库
3. 加载示例数据
4. 执行特征提取和匹配
5. 启动Web服务器

启动成功后，在浏览器中访问：**http://127.0.0.1:5000**

## 使用说明

### Web界面功能

1. **首页**：显示系统统计信息、热门岗位和人才库概览
2. **岗位列表**：浏览所有岗位信息，点击查看详情和匹配简历
3. **简历列表**：浏览所有简历信息，点击查看详情和匹配岗位
4. **智能匹配**：
   - 选择简历，系统推荐最合适的岗位
   - 选择岗位，系统推荐最合适的简历
   - 可设置推荐数量和最低匹配度阈值

### 数据格式说明

#### 招聘信息数据（jobs.csv）

| 字段名 | 说明 | 示例 |
|--------|------|------|
| job_id | 岗位ID | 1 |
| job_title | 职位名称 | 高级Python开发工程师 |
| company | 公司名称 | 科技有限公司 |
| location | 工作地点 | 北京 |
| salary | 薪资范围 | 25k-35k |
| requirements | 岗位要求 | 必须熟练掌握Python语言... |
| description | 岗位描述 | 负责公司核心产品的后端开发... |

#### 简历数据（resumes.csv）

| 字段名 | 说明 | 示例 |
|--------|------|------|
| resume_id | 简历ID | 1 |
| name | 姓名 | 张三 |
| age | 年龄 | 28 |
| education | 学历 | 本科 |
| major | 专业 | 计算机科学与技术 |
| skills | 技能 | 熟练掌握Python、Java... |
| experience | 工作经验 | 5年软件开发经验... |
| projects | 项目经验 | 1. 电商平台后端开发... |

### 关键词匹配规则

系统会自动识别岗位要求中的关键词：

- **必须类关键词**（权重较高）：
  - 匹配模式："必须"、"必需"、"要求"、"需"、"要" 等
  - 示例："必须熟练掌握Python语言" → 提取关键词 "熟练掌握Python语言"

- **优先类关键词**（权重较低）：
  - 匹配模式："优先"、"最好"、"更佳"、"加分" 等
  - 示例："优先考虑有机器学习经验者" → 提取关键词 "考虑有机器学习经验者"

## API接口说明

### 1. 获取系统统计信息

**GET** `/api/stats`

返回示例：
```json
{
  "success": true,
  "stats": {
    "job_count": 5,
    "resume_count": 5,
    "match_count": 25,
    "avg_score": 0.65,
    "min_score": 0.3,
    "max_score": 0.9
  }
}
```

### 2. 为简历匹配岗位

**POST** `/api/match/resume`

请求参数：
```json
{
  "resume_id": 1,
  "top_n": 10,
  "min_score": 0.3
}
```

返回示例：
```json
{
  "success": true,
  "resume": {
    "resume_id": 1,
    "name": "张三",
    "age": 28,
    "education": "本科",
    "major": "计算机科学与技术",
    "skills": "熟练掌握Python、Java..."
  },
  "recommendations": [
    {
      "job_id": 1,
      "job_title": "高级Python开发工程师",
      "company": "科技有限公司",
      "location": "北京",
      "salary": "25k-35k",
      "cosine_score": 0.85,
      "keyword_score": 0.75,
      "total_score": 0.8,
      "match_date": "2024-01-01 12:00:00"
    }
  ]
}
```

### 3. 为岗位匹配简历

**POST** `/api/match/job`

请求参数：
```json
{
  "job_id": 1,
  "top_n": 10,
  "min_score": 0.3
}
```

返回示例：
```json
{
  "success": true,
  "job": {
    "job_id": 1,
    "job_title": "高级Python开发工程师",
    "company": "科技有限公司",
    "location": "北京",
    "salary": "25k-35k",
    "requirements": "必须熟练掌握Python语言..."
  },
  "recommendations": [
    {
      "resume_id": 1,
      "name": "张三",
      "education": "本科",
      "major": "计算机科学与技术",
      "skills": "熟练掌握Python、Java...",
      "cosine_score": 0.85,
      "keyword_score": 0.75,
      "total_score": 0.8,
      "match_date": "2024-01-01 12:00:00"
    }
  ]
}
```

## 自定义配置

### 1. 使用自己的停用词表

编辑 `data/stopwords.txt` 文件，每行一个停用词。

### 2. 使用自己的数据

替换 `data/jobs.csv` 和 `data/resumes.csv` 文件，保持相同的CSV格式。

### 3. 调整匹配权重

在 `src/match.py` 中修改 `KeywordMatcher` 类的权重参数：

```python
self.must_weight = 0.3    # 必须类关键词权重
self.prefer_weight = 0.15  # 优先类关键词权重
self.base_weight = 0.55    # 基础权重
```

### 4. 调整特征提取参数

在 `src/feature_extract.py` 中修改特征提取参数：

```python
# TF-IDF参数
max_features=10000    # 最大特征数量
ngram_range=(1, 2)    # n-gram范围

# Word2Vec参数
vector_size=100        # 词向量维度
window=5               # 窗口大小
min_count=1            # 最小词频
```

## 扩展功能

### 1. 使用预训练的中文词向量

1. 下载预训练的中文词向量模型（如：腾讯中文词向量、百度百科词向量等）
2. 在 `src/feature_extract.py` 中使用 `Word2VecExtractor.load_pretrained()` 方法加载

```python
word2vec_extractor = Word2VecExtractor()
word2vec_extractor.load_pretrained('path/to/pretrained_model.bin', binary=True)
```

### 2. 添加更多的匹配规则

在 `src/match.py` 中扩展 `KeywordMatcher` 类，添加更多的关键词匹配模式。

### 3. 优化推荐算法

在 `src/match.py` 中调整 `cosine_weight` 和 `keyword_weight` 的比例，或尝试其他相似度计算方法。

## 性能优化建议

1. **数据量较大时**：
   - 考虑使用更高效的向量化方法
   - 可以使用近似最近邻搜索库（如FAISS）加速相似度计算

2. **实时匹配场景**：
   - 预计算所有向量并存储
   - 使用缓存机制减少重复计算

3. **大规模部署**：
   - 考虑使用分布式计算框架
   - 使用更强大的数据库（如PostgreSQL、MongoDB）

## 常见问题

### Q1: 系统启动失败，提示缺少依赖库？

A: 请确保已安装所有依赖库：
```bash
pip install -r requirements.txt
```

### Q2: 数据加载失败？

A: 请检查 `data/` 目录下的CSV文件是否存在且格式正确。

### Q3: 匹配结果不理想？

A: 可以尝试以下优化：
1. 调整停用词表，添加更多领域特定的停用词
2. 调整特征提取参数（如TF-IDF的max_features、Word2Vec的vector_size）
3. 调整匹配权重（must_weight、prefer_weight、cosine_weight、keyword_weight）
4. 使用更大规模的训练数据或预训练词向量

### Q4: 如何添加新的岗位或简历？

A: 有两种方式：
1. 直接编辑 `data/jobs.csv` 或 `data/resumes.csv` 文件
2. 扩展 `app.py` 添加数据录入的Web界面

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，欢迎提交Issue或Pull Request。
