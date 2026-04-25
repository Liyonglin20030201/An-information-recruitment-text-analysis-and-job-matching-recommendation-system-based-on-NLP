import re
import os
from datetime import datetime

try:
    from docx import Document
    HAS_PYTHON_DOCX = True
except ImportError:
    HAS_PYTHON_DOCX = False

try:
    import PyPDF2
    HAS_PYPDF2 = True
except ImportError:
    HAS_PYPDF2 = False


class ResumeParser:
    def __init__(self):
        self.name_patterns = [
            r'姓\s*名\s*[：:]\s*([^\n\r，,。；;]+)',
            r'^([^\n\r，,。；;]{2,4})\s*$',
        ]
        
        self.age_patterns = [
            r'年\s*龄\s*[：:]\s*(\d{1,2})',
            r'(\d{1,2})\s*岁',
            r'出生年月\s*[：:]\s*(\d{4})[年/\-]',
        ]
        
        self.education_patterns = [
            r'学\s*历\s*[：:]\s*([^\n\r，,。；;]+)',
            r'最高学历\s*[：:]\s*([^\n\r，,。；;]+)',
        ]
        
        self.major_patterns = [
            r'专\s*业\s*[：:]\s*([^\n\r，,。；;]+)',
            r'所学专业\s*[：:]\s*([^\n\r，,。；;]+)',
        ]
        
        self.skill_keywords = [
            '熟练掌握', '熟悉', '了解', '掌握', '精通', '擅长',
            'Python', 'Java', 'C\+\+', 'C#', 'JavaScript', 'Go', 'Rust', 'PHP', 'Ruby', 'Swift', 'Kotlin',
            'Django', 'Flask', 'Spring', 'Spring Boot', 'Vue', 'React', 'Angular',
            'MySQL', 'PostgreSQL', 'Oracle', 'MongoDB', 'Redis', 'Elasticsearch',
            '机器学习', '深度学习', 'NLP', '自然语言处理', '计算机视觉', '数据挖掘',
            '数据分析', '数据可视化', 'TensorFlow', 'PyTorch', 'Keras',
            'Linux', 'Docker', 'Kubernetes', 'Git', 'AWS', '阿里云', '腾讯云',
            '产品经理', 'UI设计', 'UX设计', '前端开发', '后端开发', '全栈开发',
        ]
        
        self.experience_keywords = [
            '工作经验', '工作经历', '项目经验', '职业经历', '实习经历',
            '工作时间', '任职时间', '在职时间',
        ]
        
        self.project_keywords = [
            '项目经验', '项目经历', '参与项目', '负责项目',
            '项目名称', '项目描述', '项目职责', '项目成果',
        ]
        
        self.education_levels = [
            '高中', '中专', '大专', '专科', '本科', '学士',
            '硕士', '研究生', '博士', '博士后', 'MBA', 'EMBA'
        ]
    
    def _extract_with_patterns(self, text, patterns):
        for pattern in patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            if matches:
                for match in matches:
                    if match and len(match.strip()) > 0:
                        return match.strip()
        return None
    
    def _extract_name(self, text, lines):
        name = self._extract_with_patterns(text, self.name_patterns)
        if name:
            return name
        
        if lines and len(lines) > 0:
            first_line = lines[0].strip()
            if 2 <= len(first_line) <= 4 and not any(c.isdigit() for c in first_line):
                if not any(kw in first_line for kw in ['简历', '个人', '求职', '姓名', '电话', '邮箱']):
                    return first_line
        
        for line in lines:
            line = line.strip()
            if 2 <= len(line) <= 4 and not any(c.isdigit() for c in line):
                has_chinese = any('\u4e00' <= c <= '\u9fff' for c in line)
                if has_chinese:
                    return line
        
        return None
    
    def _extract_age(self, text):
        age = self._extract_with_patterns(text, self.age_patterns)
        if age:
            if age.isdigit():
                age_int = int(age)
                if 16 <= age_int <= 70:
                    return age_int
            
            if len(age) == 4:
                try:
                    birth_year = int(age)
                    current_year = datetime.now().year
                    calculated_age = current_year - birth_year
                    if 16 <= calculated_age <= 70:
                        return calculated_age
                except:
                    pass
        
        return None
    
    def _extract_education(self, text):
        education = self._extract_with_patterns(text, self.education_patterns)
        if education:
            return education
        
        for edu in self.education_levels:
            if edu in text:
                return edu
        
        return None
    
    def _extract_major(self, text):
        major = self._extract_with_patterns(text, self.major_patterns)
        if major:
            return major
        
        education = self._extract_education(text)
        if education:
            patterns = [
                rf'{education}\s*[，,。；;\s]*([^\n\r，,。；;]{2,20})',
            ]
            for pattern in patterns:
                matches = re.findall(pattern, text)
                for match in matches:
                    if match and len(match.strip()) > 1:
                        if not any(kw in match for kw in ['学历', '专业', '学校', '学院', '大学']):
                            return match.strip()
        
        return None
    
    def _extract_skills(self, text):
        skills = []
        
        for skill in self.skill_keywords:
            if re.search(r'\b' + re.escape(skill) + r'\b', text, re.IGNORECASE):
                skills.append(skill)
        
        skill_patterns = [
            r'熟练掌握\s*([^\n\r，,。；;]+)',
            r'熟悉\s*([^\n\r，,。；;]+)',
            r'掌握\s*([^\n\r，,。；;]+)',
            r'精通\s*([^\n\r，,。；;]+)',
            r'了解\s*([^\n\r，,。；;]+)',
            r'擅长\s*([^\n\r，,。；;]+)',
            r'技能\s*[：:]\s*([^\n\r]+)',
            r'专业技能\s*[：:]\s*([^\n\r]+)',
        ]
        
        for pattern in skill_patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if match and len(match.strip()) > 0:
                    items = re.split(r'[，,、；;\s]+', match.strip())
                    for item in items:
                        item = item.strip()
                        if item and len(item) >= 2 and item not in skills:
                            skills.append(item)
        
        return list(set(skills))
    
    def _extract_experience(self, text, lines):
        experience_sections = []
        current_section = []
        in_experience = False
        
        for line in lines:
            line_stripped = line.strip()
            
            is_experience_keyword = any(kw in line_stripped for kw in ['工作经验', '工作经历', '职业经历', '实习经历'])
            is_project_keyword = any(kw in line_stripped for kw in ['项目经验', '项目经历'])
            is_other_keyword = any(kw in line_stripped for kw in ['教育背景', '技能', '自我评价', '个人信息'])
            
            if is_experience_keyword:
                if current_section:
                    experience_sections.append('\n'.join(current_section))
                current_section = [line_stripped]
                in_experience = True
            elif is_project_keyword or is_other_keyword:
                if in_experience and current_section:
                    experience_sections.append('\n'.join(current_section))
                current_section = []
                in_experience = False
            elif in_experience:
                current_section.append(line_stripped)
        
        if in_experience and current_section:
            experience_sections.append('\n'.join(current_section))
        
        if experience_sections:
            return '\n\n'.join(experience_sections)
        
        return None
    
    def _extract_projects(self, text, lines):
        project_sections = []
        current_section = []
        in_project = False
        
        for line in lines:
            line_stripped = line.strip()
            
            is_project_keyword = any(kw in line_stripped for kw in ['项目经验', '项目经历', '参与项目', '负责项目'])
            is_other_keyword = any(kw in line_stripped for kw in ['工作经验', '教育背景', '技能', '自我评价', '个人信息'])
            
            if is_project_keyword:
                if current_section:
                    project_sections.append('\n'.join(current_section))
                current_section = [line_stripped]
                in_project = True
            elif is_other_keyword:
                if in_project and current_section:
                    project_sections.append('\n'.join(current_section))
                current_section = []
                in_project = False
            elif in_project:
                current_section.append(line_stripped)
        
        if in_project and current_section:
            project_sections.append('\n'.join(current_section))
        
        if project_sections:
            return '\n\n'.join(project_sections)
        
        return None
    
    def parse_text(self, text):
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        result = {
            'name': self._extract_name(text, lines),
            'age': self._extract_age(text),
            'education': self._extract_education(text),
            'major': self._extract_major(text),
            'skills': self._extract_skills(text),
            'experience': self._extract_experience(text, lines),
            'projects': self._extract_projects(text, lines),
            'raw_text': text,
        }
        
        return result
    
    def parse_docx(self, file_path):
        if not HAS_PYTHON_DOCX:
            raise ImportError("python-docx 库未安装，请运行: pip install python-docx")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        doc = Document(file_path)
        text_parts = []
        
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
        
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    if cell.text.strip():
                        row_text.append(cell.text)
                if row_text:
                    text_parts.append(' '.join(row_text))
        
        full_text = '\n'.join(text_parts)
        return self.parse_text(full_text)
    
    def parse_pdf(self, file_path):
        if not HAS_PYPDF2:
            raise ImportError("PyPDF2 库未安装，请运行: pip install PyPDF2")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        text_parts = []
        
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        
        full_text = '\n'.join(text_parts)
        
        if not full_text or len(full_text.strip()) < 10:
            raise ValueError(f"PDF 文本提取失败或内容过短，无法解析。可能是扫描版 PDF 或内容为空。")
        
        return self.parse_text(full_text)
    
    def parse_file(self, file_path):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.docx':
            return self.parse_docx(file_path)
        elif ext == '.pdf':
            return self.parse_pdf(file_path)
        elif ext == '.doc':
            raise ValueError("不支持 .doc 格式，请转换为 .docx 格式")
        else:
            raise ValueError(f"不支持的文件格式: {ext}，仅支持 .docx 和 .pdf 格式")
    
    def get_combined_text(self, parsed_data):
        parts = []
        
        if parsed_data.get('skills'):
            parts.append(' '.join(parsed_data['skills']))
        
        if parsed_data.get('experience'):
            parts.append(parsed_data['experience'])
        
        if parsed_data.get('projects'):
            parts.append(parsed_data['projects'])
        
        if parsed_data.get('major'):
            parts.append(parsed_data['major'])
        
        if parsed_data.get('education'):
            parts.append(parsed_data['education'])
        
        return ' '.join(parts) if parts else parsed_data.get('raw_text', '')


if __name__ == "__main__":
    parser = ResumeParser()
    
    test_resume = """
张三
28岁
电话：13800138000
邮箱：zhangsan@email.com

个人信息
姓名：张三
年龄：28岁
学历：本科
专业：计算机科学与技术

教育背景
2016.09 - 2020.06  北京大学  计算机科学与技术  本科

工作经验
2020.07 - 至今  科技有限公司  Python开发工程师
- 熟练掌握Python语言，熟悉Django和Flask框架
- 参与电商平台后端开发，负责用户系统和订单系统
- 熟悉MySQL、PostgreSQL数据库，了解Redis缓存

项目经验
电商平台后端开发
- 项目描述：负责公司核心电商平台的后端开发
- 技术栈：Python、Django、MySQL、Redis
- 职责：用户系统、订单系统的设计与开发

技能
熟练掌握：Python、Django、Flask、MySQL
熟悉：PostgreSQL、Redis、Linux、Git
了解：Docker、Kubernetes
"""
    
    print("测试简历解析功能:")
    result = parser.parse_text(test_resume)
    
    print(f"\n解析结果:")
    print(f"  姓名: {result['name']}")
    print(f"  年龄: {result['age']}")
    print(f"  学历: {result['education']}")
    print(f"  专业: {result['major']}")
    print(f"  技能: {result['skills']}")
    print(f"  工作经验: {result['experience'][:100] if result['experience'] else '无'}...")
    print(f"  项目经验: {result['projects'][:100] if result['projects'] else '无'}...")
    
    print(f"\n组合文本:")
    combined = parser.get_combined_text(result)
    print(f"  {combined[:200]}...")
