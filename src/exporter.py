import os
import json
from datetime import datetime

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, Border, Side, PatternFill
    from openpyxl.utils.dataframe import dataframe_to_rows
    from openpyxl.utils import get_column_letter
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False


class ExcelExporter:
    def __init__(self):
        if not HAS_OPENPYXL:
            raise ImportError("openpyxl 库未安装，请运行: pip install openpyxl")
        
        self.header_font = Font(bold=True, size=12, color="FFFFFF")
        self.header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        self.alternate_fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")
        self.thin_border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        self.center_align = Alignment(horizontal="center", vertical="center")
        self.wrap_align = Alignment(horizontal="left", vertical="center", wrap_text=True)
    
    def _auto_width(self, ws):
        for column in ws.columns:
            max_length = 0
            column_letter = get_column_letter(column[0].column)
            
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[column_letter].width = adjusted_width
    
    def _format_header(self, ws, headers, start_row=1):
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=start_row, column=col, value=header)
            cell.font = self.header_font
            cell.fill = self.header_fill
            cell.alignment = self.center_align
            cell.border = self.thin_border
    
    def _format_data_row(self, ws, row_data, row_num):
        for col, value in enumerate(row_data, 1):
            cell = ws.cell(row=row_num, column=col, value=value)
            cell.border = self.thin_border
            
            if row_num % 2 == 0:
                cell.fill = self.alternate_fill
            
            if isinstance(value, (int, float)):
                cell.alignment = self.center_align
            else:
                cell.alignment = self.wrap_align
    
    def export_job_matches(self, job_info, matches, output_path, include_weight_config=True):
        wb = Workbook()
        
        ws_summary = wb.active
        ws_summary.title = "报告概览"
        
        summary_headers = ["报告类型", "岗位匹配推荐报告"]
        summary_data = [
            ["生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            ["岗位ID", job_info.get('job_id', '')],
            ["职位名称", job_info.get('job_title', '')],
            ["公司名称", job_info.get('company', '')],
            ["工作地点", job_info.get('location', '')],
            ["薪资范围", job_info.get('salary', '')],
            ["推荐简历数量", len(matches)],
        ]
        
        for row_num, row_data in enumerate(summary_headers, 1):
            ws_summary.cell(row=row_num, column=1, value=row_data[0]).font = Font(bold=True)
            ws_summary.cell(row=row_num, column=2, value=row_data[1])
        
        for row_num, row_data in enumerate(summary_data, len(summary_headers) + 2):
            ws_summary.cell(row=row_num, column=1, value=row_data[0]).font = Font(bold=True)
            ws_summary.cell(row=row_num, column=2, value=row_data[1])
        
        self._auto_width(ws_summary)
        
        ws_matches = wb.create_sheet("匹配结果")
        
        match_headers = [
            "排名", "简历ID", "姓名", "学历", "专业",
            "余弦相似度", "关键词得分", "总得分", "加权得分",
            "是否通过筛选", "筛选原因"
        ]
        
        self._format_header(ws_matches, match_headers)
        
        for rank, match in enumerate(matches, 1):
            row_data = [
                rank,
                match.get('resume_id', ''),
                match.get('name', ''),
                match.get('education', ''),
                match.get('major', ''),
                round(match.get('cosine_score', 0), 4),
                round(match.get('keyword_score', 0), 4),
                round(match.get('total_score', 0), 4),
                round(match.get('weighted_score', match.get('total_score', 0)), 4),
                "是" if match.get('passed_filter', True) else "否",
                match.get('filter_reason', '')
            ]
            self._format_data_row(ws_matches, row_data, rank + 1)
        
        self._auto_width(ws_matches)
        
        ws_details = wb.create_sheet("简历详情")
        
        detail_headers = [
            "简历ID", "姓名", "年龄", "学历", "专业",
            "技能", "工作经历", "项目经验"
        ]
        
        self._format_header(ws_details, detail_headers)
        
        for row_num, match in enumerate(matches, 2):
            row_data = [
                match.get('resume_id', ''),
                match.get('name', ''),
                match.get('age', ''),
                match.get('education', ''),
                match.get('major', ''),
                match.get('skills', ''),
                match.get('experience', ''),
                match.get('projects', '')
            ]
            self._format_data_row(ws_details, row_data, row_num)
        
        self._auto_width(ws_details)
        
        if include_weight_config and job_info.get('weight_config'):
            ws_config = wb.create_sheet("权重配置")
            
            config_headers = ["关键词", "权重", "类型"]
            self._format_header(ws_config, config_headers)
            
            weight_config = job_info.get('weight_config', {})
            keywords = weight_config.get('keywords', {})
            must_keywords = set(weight_config.get('must_keywords', []))
            exclude_keywords = set(weight_config.get('exclude_keywords', []))
            
            row_num = 2
            for keyword, weight in keywords.items():
                keyword_type = "普通"
                if keyword in must_keywords:
                    keyword_type = "必须项"
                elif keyword in exclude_keywords:
                    keyword_type = "排除项"
                
                row_data = [keyword, weight, keyword_type]
                self._format_data_row(ws_config, row_data, row_num)
                row_num += 1
            
            self._auto_width(ws_config)
        
        ws_requirements = wb.create_sheet("岗位要求")
        
        req_headers = ["字段", "内容"]
        self._format_header(ws_requirements, req_headers)
        
        req_data = [
            ["岗位要求", job_info.get('requirements', '')],
            ["岗位描述", job_info.get('description', '')],
        ]
        
        for row_num, row_data in enumerate(req_data, 2):
            self._format_data_row(ws_requirements, row_data, row_num)
        
        self._auto_width(ws_requirements)
        
        wb.save(output_path)
        return output_path
    
    def export_resume_matches(self, resume_info, matches, output_path, include_weight_configs=True):
        wb = Workbook()
        
        ws_summary = wb.active
        ws_summary.title = "报告概览"
        
        summary_headers = ["报告类型", "简历岗位推荐报告"]
        summary_data = [
            ["生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            ["简历ID", resume_info.get('resume_id', '')],
            ["姓名", resume_info.get('name', '')],
            ["年龄", resume_info.get('age', '')],
            ["学历", resume_info.get('education', '')],
            ["专业", resume_info.get('major', '')],
            ["推荐岗位数量", len(matches)],
        ]
        
        for row_num, row_data in enumerate(summary_headers, 1):
            ws_summary.cell(row=row_num, column=1, value=row_data[0]).font = Font(bold=True)
            ws_summary.cell(row=row_num, column=2, value=row_data[1])
        
        for row_num, row_data in enumerate(summary_data, len(summary_headers) + 2):
            ws_summary.cell(row=row_num, column=1, value=row_data[0]).font = Font(bold=True)
            ws_summary.cell(row=row_num, column=2, value=row_data[1])
        
        self._auto_width(ws_summary)
        
        ws_matches = wb.create_sheet("匹配结果")
        
        match_headers = [
            "排名", "岗位ID", "职位名称", "公司名称", "工作地点", "薪资范围",
            "余弦相似度", "关键词得分", "总得分", "加权得分",
            "是否通过筛选", "筛选原因"
        ]
        
        self._format_header(ws_matches, match_headers)
        
        for rank, match in enumerate(matches, 1):
            row_data = [
                rank,
                match.get('job_id', ''),
                match.get('job_title', ''),
                match.get('company', ''),
                match.get('location', ''),
                match.get('salary', ''),
                round(match.get('cosine_score', 0), 4),
                round(match.get('keyword_score', 0), 4),
                round(match.get('total_score', 0), 4),
                round(match.get('weighted_score', match.get('total_score', 0)), 4),
                "是" if match.get('passed_filter', True) else "否",
                match.get('filter_reason', '')
            ]
            self._format_data_row(ws_matches, row_data, rank + 1)
        
        self._auto_width(ws_matches)
        
        ws_details = wb.create_sheet("简历信息")
        
        detail_headers = [
            "简历ID", "姓名", "年龄", "学历", "专业",
            "技能", "工作经历", "项目经验"
        ]
        
        self._format_header(ws_details, detail_headers)
        
        row_data = [
            resume_info.get('resume_id', ''),
            resume_info.get('name', ''),
            resume_info.get('age', ''),
            resume_info.get('education', ''),
            resume_info.get('major', ''),
            resume_info.get('skills', ''),
            resume_info.get('experience', ''),
            resume_info.get('projects', '')
        ]
        self._format_data_row(ws_details, row_data, 2)
        
        self._auto_width(ws_details)
        
        if include_weight_configs:
            ws_all_configs = wb.create_sheet("各岗位权重配置")
            
            config_headers = ["岗位ID", "职位名称", "关键词", "权重", "类型"]
            self._format_header(ws_all_configs, config_headers)
            
            row_num = 2
            for match in matches:
                if match.get('weight_config_snapshot'):
                    try:
                        config = json.loads(match['weight_config_snapshot']) if isinstance(match['weight_config_snapshot'], str) else match['weight_config_snapshot']
                        keywords = config.get('keywords', {})
                        must_keywords = set(config.get('must_keywords', []))
                        exclude_keywords = set(config.get('exclude_keywords', []))
                        
                        for keyword, weight in keywords.items():
                            keyword_type = "普通"
                            if keyword in must_keywords:
                                keyword_type = "必须项"
                            elif keyword in exclude_keywords:
                                keyword_type = "排除项"
                            
                            row_data = [
                                match.get('job_id', ''),
                                match.get('job_title', ''),
                                keyword,
                                weight,
                                keyword_type
                            ]
                            self._format_data_row(ws_all_configs, row_data, row_num)
                            row_num += 1
                    except:
                        pass
        
            self._auto_width(ws_all_configs)
        
        wb.save(output_path)
        return output_path
    
    def export_batch_history(self, batch_info, history_records, output_path):
        wb = Workbook()
        
        ws_summary = wb.active
        ws_summary.title = "批次概览"
        
        summary_headers = ["报告类型", "匹配历史批次报告"]
        summary_data = [
            ["生成时间", datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            ["批次ID", batch_info.get('batch_id', '')],
            ["批次类型", batch_info.get('batch_type', '')],
            ["批次描述", batch_info.get('description', '')],
            ["创建时间", batch_info.get('created_at', '')],
            ["匹配记录数", len(history_records)],
        ]
        
        for row_num, row_data in enumerate(summary_headers, 1):
            ws_summary.cell(row=row_num, column=1, value=row_data[0]).font = Font(bold=True)
            ws_summary.cell(row=row_num, column=2, value=row_data[1])
        
        for row_num, row_data in enumerate(summary_data, len(summary_headers) + 2):
            ws_summary.cell(row=row_num, column=1, value=row_data[0]).font = Font(bold=True)
            ws_summary.cell(row=row_num, column=2, value=row_data[1])
        
        self._auto_width(ws_summary)
        
        ws_history = wb.create_sheet("历史记录")
        
        history_headers = [
            "岗位ID", "职位名称", "简历ID", "姓名",
            "余弦相似度", "关键词得分", "总得分", "加权得分",
            "是否通过筛选", "筛选原因", "匹配时间"
        ]
        
        self._format_header(ws_history, history_headers)
        
        for row_num, record in enumerate(history_records, 2):
            row_data = [
                record.get('job_id', ''),
                record.get('job_title', ''),
                record.get('resume_id', ''),
                record.get('name', ''),
                round(record.get('cosine_score', 0), 4),
                round(record.get('keyword_score', 0), 4),
                round(record.get('total_score', 0), 4),
                round(record.get('weighted_score', record.get('total_score', 0)), 4),
                "是" if record.get('passed_filter', 1) == 1 else "否",
                record.get('filter_reason', ''),
                record.get('created_at', '')
            ]
            self._format_data_row(ws_history, row_data, row_num)
        
        self._auto_width(ws_history)
        
        ws_configs = wb.create_sheet("权重配置快照")
        
        config_headers = ["岗位ID", "职位名称", "关键词", "权重", "类型"]
        self._format_header(ws_configs, config_headers)
        
        row_num = 2
        seen_configs = set()
        for record in history_records:
            if record.get('weight_config_snapshot'):
                config_key = f"{record.get('job_id', '')}"
                if config_key in seen_configs:
                    continue
                seen_configs.add(config_key)
                
                try:
                    config = json.loads(record['weight_config_snapshot']) if isinstance(record['weight_config_snapshot'], str) else record['weight_config_snapshot']
                    keywords = config.get('keywords', {})
                    must_keywords = set(config.get('must_keywords', []))
                    exclude_keywords = set(config.get('exclude_keywords', []))
                    
                    for keyword, weight in keywords.items():
                        keyword_type = "普通"
                        if keyword in must_keywords:
                            keyword_type = "必须项"
                        elif keyword in exclude_keywords:
                            keyword_type = "排除项"
                        
                        row_data = [
                            record.get('job_id', ''),
                            record.get('job_title', ''),
                            keyword,
                            weight,
                            keyword_type
                        ]
                        self._format_data_row(ws_configs, row_data, row_num)
                        row_num += 1
                except:
                    pass
        
        self._auto_width(ws_configs)
        
        wb.save(output_path)
        return output_path


if __name__ == "__main__":
    print("测试Excel导出功能:")
    
    exporter = ExcelExporter()
    
    test_job_info = {
        'job_id': 1,
        'job_title': '高级Python开发工程师',
        'company': '科技有限公司',
        'location': '北京',
        'salary': '25k-35k',
        'requirements': '必须熟练掌握Python语言，熟悉Django或Flask框架...',
        'description': '负责公司核心产品的后端开发工作...',
        'weight_config': {
            'keywords': {'Python': 1.5, 'Django': 1.3, 'Flask': 1.2},
            'must_keywords': ['Python'],
            'exclude_keywords': []
        }
    }
    
    test_matches = [
        {
            'resume_id': 1,
            'name': '张三',
            'age': 28,
            'education': '本科',
            'major': '计算机科学与技术',
            'skills': 'Python, Django, Flask, MySQL',
            'experience': '5年软件开发经验...',
            'projects': '电商平台开发...',
            'cosine_score': 0.85,
            'keyword_score': 0.75,
            'total_score': 0.8,
            'weighted_score': 0.85,
            'passed_filter': True,
            'filter_reason': ''
        },
        {
            'resume_id': 2,
            'name': '李四',
            'age': 26,
            'education': '硕士',
            'major': '软件工程',
            'skills': 'Python, Flask, PostgreSQL',
            'experience': '3年开发经验...',
            'projects': '数据分析平台...',
            'cosine_score': 0.75,
            'keyword_score': 0.65,
            'total_score': 0.7,
            'weighted_score': 0.72,
            'passed_filter': True,
            'filter_reason': ''
        }
    ]
    
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'test_export.xlsx')
    output_path = os.path.abspath(output_path)
    
    print(f"\n导出岗位匹配报告到: {output_path}")
    result = exporter.export_job_matches(test_job_info, test_matches, output_path)
    print(f"导出成功: {result}")
    
    print("\nExcel导出模块测试完成!")
