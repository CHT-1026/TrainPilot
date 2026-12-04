"""企业知识问题判定：决定对话是否走企业语料，而不是 OA 制度库。"""
import re

# 明确属于企业知识库（公司/产品/客户/经营/研发/售后等）的主题词。
ENTERPRISE_HINTS = (
    "澜图", "lantu", "公司叫", "公司名", "公司名称", "企业名称", "全称", "简称", "简介", "总部", "成立",
    "业务", "经营范围", "主营业务", "业务范围", "产品与服务", "服务范围", "做什么", "从事",
    "员工人数", "营收", "营业收入", "净利润", "毛利率", "财报", "投资者", "分红",
    "产品", "机器人", "lt-r", "lt-s", "lt-amr", "lt-c", "lt-v3d", "lantutwin",
    "客户案例", "客户清单", "解决方案", "标杆客户", "项目复盘",
    "研发投入", "研发人员", "研究所", "专利", "知识产权",
    "售后", "sla", "服务网点", "备件", "保修", "召回", "客户投诉", "远程诊断",
    "半导体", "晶圆", "锂电", "叠片", "光伏", "串焊", "3c", "家电", "汽车零部件",
    "董事会", "组织架构", "部门职责", "高管", "汇报关系",
    "校招", "社招", "职级", "薪酬", "绩效制度", "培训体系", "新员工培训",
    "数字化", "技术架构", "控制系统", "云平台", "数据平台", "边缘计算", "ipd",
    "产能", "制造基地", "供应商", "采购账期", "付款账期",
    "出口管制", "两用物项", "数据分级", "商业贿赂", "合同模板", "合规",
    "战略", "预算", "成本", "esg", "质量体系", "安全投入", "会议纪要",
    "差旅标准", "考勤制度", "远程办公", "折扣审批", "服务等级",
)

# OA 制度与流程类问题优先使用原有制度库，避免与企业语料混用。
OA_HINTS = (
    "请假", "年假", "调休", "加班", "考勤", "打卡", "补卡",
    "审批", "申请", "报销", "发票", "离职", "交接", "试用期", "转正",
    "招聘", "面试", "薪酬", "工资", "福利", "补贴", "培训",
    "食堂", "班车", "门禁", "工位", "宿舍",
)

OA_POLICY_TERMS = (
    "请假", "年假", "调休", "加班", "考勤", "打卡", "补卡", "报销", "发票",
    "离职", "交接", "试用期", "转正", "食堂", "班车", "门禁", "工位", "宿舍",
)


def looks_enterprise(text: str) -> bool:
    lowered = (text or "").lower()
    if not lowered.strip():
        return False
    if any(hint in lowered for hint in ENTERPRISE_HINTS):
        return True
    # 公司/企业主体 + 知识型问法（名称、业务、经营、简介、总部、成立等）。
    if re.search(r"(公司|企业|贵司|贵公司|我们).{0,12}(名称|叫什么|名字|全称|简称|简介|介绍|概况|业务|经营范围|主营|做什么|从事|哪些产品|哪些服务|总部|成立|多少人|在哪里|哪家)", lowered):
        return True
    return False


def looks_oa_policy(text: str) -> bool:
    """明确的 OA 制度/流程问题应优先使用制度库。"""
    lowered = (text or "").lower()
    return any(hint in lowered for hint in OA_POLICY_TERMS)


def looks_oa_action(text: str) -> bool:
    lowered = (text or "").lower()
    return any(hint in lowered for hint in OA_HINTS)


def looks_oa_policy_question(text: str) -> bool:
    """Recover explicit policy questions misclassified as chat, not write requests."""
    text = (text or "").strip()
    if not looks_oa_policy(text):
        return False
    if re.search(
        r"(?:帮我|替我|给我).{0,6}(?:提交|请假|撤销|撤回|审批)"
        r"|^(?:我要|我想|我需要)(?:申请|提交|办理)?(?:请假|撤销|撤回)"
        r"|^(?:请|麻烦)(?:帮我)?(?:提交|撤销|撤回|批准|驳回|通过)", text
    ):
        return False
    return bool(re.search(r"多少|几天|几点|何时|什么时候|如何|怎么|规定|制度|流程|标准|办法|政策|条件|材料", text))
