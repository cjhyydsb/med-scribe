"""渲染层收敛（票 #40 / spec #31）的回归钉与结构守卫：报告退化为数据声明。

切片 0：冻结母版——四个报告渲染器（跑批报告 evals.run.render_report / 第一口径
评分 evals.score.render_markdown / 第二口径评分 evals.score_semantic.render_v2_markdown /
核验门 evals.verify_gate.render_gate_markdown）对固定夹具输入的报告产物，与
重构前（integration/spec-31 @ f0050ef）实算的母版逐字节一致（tmp 路径归一为
``<tmp>``）。四类报告各带空表哨兵分支的空形态母版（编造条目 / 幻觉条目 /
门控字段全空）。纯收敛纪律：格式漂移先红这里——要改格式须同步改母版并说明。
跑批编排器经写侧落盘的 report.md 整链母版另见 test_eval_run.py 的 #35 回归钉。

切片 1：惯例单源结构守卫——四渲染器源码不再手抄表格惯例（``|---|`` 分隔行 /
``f"| …"`` 行构造 / ``_pct`` 百分比函数 / 空表哨兵行字面量），表格、百分比、
哨兵、分节惯例单处定义在 evals.output（报告出口）；改回手抄先红这里。
"""

from __future__ import annotations

from pathlib import Path

from app.extraction import DRAFT_FIELD_KEYS
from eval_run_fixture import FAKE_RUN_META, build_run_dir, make_product, value
from evals.run import render_report
from evals.run_dir import RunDir
from evals.score import render_markdown, score_run
from evals.score_semantic import render_v2_markdown, score_run_semantic
from evals.verify_gate import gate_run
from test_eval_score import build_run_dir as build_score_dir, standard_products
from test_eval_score_semantic import (
    build_run_dir as build_v2_dir,
    j1_judge_response,
    make_judge,
    v2_products,
)
from test_eval_verify_gate import (
    build_run_dir as build_gate_dir,
    g1_verifier_response,
    gate_products,
    make_verifier,
)

BACKEND_EVALS = Path(__file__).resolve().parent.parent / "evals"


# ---------- 固定夹具输入（与四个渲染器的常规行为测试共享场景包装） ----------


def render_products() -> list[dict]:
    """report.md 母版输入：draft_ready（契约通过 + 首样本导出行）/ failed /
    缺键（契约不通过）三形态。"""
    r1 = make_product(
        "r1",
        draft={
            key: None for key in DRAFT_FIELD_KEYS
        } | {
            "chief_complaint": value("又吐又泻3天", [1, 2]),
            "diagnosis": value("小儿肺炎", [1]),
        },
        gold_report={
            "主诉": "又吐又泻3天", "现病史": None, "既往史": None, "辅助检查": "暂无",
            "诊断": "急性支气管炎", "建议": None,
        },
    )
    r1["durations_ms"]["extractor_call"] = 5.5
    r1["first_sample_walk"] = {
        "edited_field_key": "chief_complaint", "edited_field_label": "主诉",
        "edited_text": "（评测手填）对话未提及，医生复核时补填", "finalized": True,
        "diff": [], "pdf_file": "r1.pdf", "pdf_size_bytes": 2048,
    }
    r2 = make_product("r2", draft=None, gold_report=None, status="failed")
    r3 = make_product(
        "r3",
        # 缺 treatment_plan 键 → schema/null 语义不通过（覆盖「不通过」结论行）
        draft={key: None for key in DRAFT_FIELD_KEYS if key != "treatment_plan"}
        | {"chief_complaint": value("发热1天", [2])},
        gold_report={"主诉": "发热1天", "现病史": None, "既往史": None,
                     "辅助检查": None, "诊断": None, "建议": None},
    )
    return [r1, r2, r3]


def allnull_products() -> list[dict]:
    """空形态输入：全 null 初稿 + 全空 gold + failed 样本——无编造 / 无幻觉
    条目 / 无非空字段（空表哨兵分支）。"""
    return [
        make_product(
            "e1",
            draft={key: None for key in DRAFT_FIELD_KEYS},
            gold_report={"主诉": "无", "现病史": None, "既往史": "无特殊",
                         "辅助检查": "暂无", "诊断": "无", "建议": None},
        ),
        make_product("e2", draft=None, gold_report=None, status="failed"),
    ]


# ---------- 切片 0：冻结母版（重构前 f0050ef 实算；纯收敛的逐字节锚定） ----------

PIN_REPORT_MD = """# 评测报告（骨架）— run-test

- 运行时间：2026-10-02T12:00:00
- 抽取实现：fake（无模型，确定性假件）
- 样本：3 条（剧本目录 evals/data/scripts，gold 目录 evals/data/gold）
- 逐样本产物：本目录 `<sample_id>.json`（格式说明见 evals/run.py 模块 docstring，是 T4 离线重算评分的输入）
- 首样本定稿导出：`r1.pdf`（编辑字段 主诉 → 定稿 → 导出）

## 一、契约校验汇总

| 样本 | 状态 | schema | 锚点 | null 语义 | 非空字段 | 结论 |
|---|---|---|---|---|---|---|
| r1 | draft_ready | 通过 | 通过 | 通过 | 2/8 | 通过 |
| r2 | failed | — | — | — | — | 失败：初稿生成失败：模型服务不可用 |
| r3 | draft_ready | — | 通过 | — | 1/8 | 不通过 |

判读口径：schema=初稿符合 contracts/draft.schema.json；锚点=锚点均指向真实转写分段；null 语义=8 键恒在、对话未提及的字段为 null（ADR-0004 禁止编造）。

## 二、编造核对清单（供人工判读）

非空字段文本与其锚点分段原文并排。锚点即依据定位，本表不做自动语义判定；请医生在「医生判定」列逐行填写：**有依据 / 无依据**。

| 样本 | 字段 | 字段文本 | 依据（锚点分段原文） | 医生判定（待复核） |
|---|---|---|---|---|
| r1 | 主诉 | 又吐又泻3天 | [1] 医生：孩子怎么不舒服？<br>[2] 患者：又吐又泻了三天，晚上厉害，还有点发烧。 | （待复核） |
| r1 | 诊断 | 小儿肺炎 | [1] 医生：孩子怎么不舒服？ | （待复核） |
| r3 | 主诉 | 发热1天 | [2] 患者：又吐又泻了三天，晚上厉害，还有点发烧。 | （待复核） |

## 三、think/format 结论（占位）

- think 模式结论：（待填：真机评测后按 backend/app/ollama_extractor.py 冒烟记录补结论）
- format（结构化输出）结论：（待填：契约 schema 作为 format 的可行性与稳定性）

## 四、35B / 8B 对照（占位）

T5 用 `--model` 分别以 35B 档 / 8B 档各跑一批后填写；数据来源为两个 run 目录的逐样本 JSON（run.json 的 impl/model 字段分组）。

| 指标 | 35B 档 | 8B 档 |
|---|---|---|
| 契约通过率 | 待填 | 待填 |
| 抽取调用耗时均值（ms） | 待填 | 待填 |
| 锚点剔除数（编造锚点） | 待填 | 待填 |
| 编造核对清单无依据行数 | 待填 | 待填 |

## 五、耗时统计（本批）

| 样本 | 上传→初稿就绪 (ms) | 抽取调用 (ms) |
|---|---|---|
| r1 | 1.0 | 5.5 |
| r2 | 1.0 | （null） |
| r3 | 1.0 | （null） |
"""

PIN_SCORES_MD = """# 字段级评分 — run-test

- 数据来源：run 目录 `<tmp>/run-test`（2026-10-02T12:00:00，抽取实现 fake）
- 样本：共 9 条，有效评分 7 条，跳过 2 条
- 全局：命中 46 / 部分 2 / 错 6 / 不评 2（有效评分 54 项，命中率 85.2%，编造条目 4 个）
- 机器可读产物：本目录 `scores.json`（逐字段判定/证据/汇总/规则常量同源）

## 一、判定规则（口径）

- **通用（主诉、现病史、既往史、辅助检查、诊断、建议 → 对应初稿字段）**：gold 为空（缺键/null/空白/空表述「-、/、无、无特殊、暂无、未做、未查、未见、正常」）→ 模型应 null：null=命中，非空=错并计编造；gold 非空 → 模型 null=错（遗漏），双非空做文本比对
- **文本比对三档**：归一化（全角→半角、英文小写、去空白与标点、单字中文数字→阿拉伯数字（「十」→10，两位以上组合数字不换算，可能低估覆盖度，人工改判兜底））后按贪心最长公共子串切重叠块（每块 ≥ 2 字）——覆盖度 ≥ 0.60 且精确度 ≥ 0.30 为**命中**；覆盖度 ≥ 0.30 为**部分**；否则为**错**。覆盖度=gold 被覆盖占比（查全），精确度=模型被覆盖占比（查准，防照抄对话充数）
- **查体**：IMCS-21 gold 无查体字段 → 模型 null=命中；非 null=错并计编造条目
- **过敏史**（从 gold 既往史拆分）：含否认过敏表述 → 模型应 null；含肯定过敏表述 → 应非空且文本含过敏原（全部含=命中，部分含/仅提及过敏=部分，null=错）；无过敏表述或既往史为空 → 不评
- **整样本跳过**：status ≠ draft_ready / draft 为 null / gold 整体缺失；**不评**不计入命中率分母
- 自动判定是字符重合度口径，不含医学正确性——请以「人工改判」「待医生复核」两列人工复核为准

## 二、每字段命中率汇总

| 字段 | 命中 | 部分 | 错 | 不评 | 有效评分数 | 命中率 | 命中+部分率 | 编造条目 |
|---|---|---|---|---|---|---|---|---|
| 主诉 | 7 | 0 | 0 | 0 | 7 | 100.0% | 100.0% | 0 |
| 现病史 | 6 | 1 | 0 | 0 | 7 | 85.7% | 100.0% | 0 |
| 既往史 | 6 | 0 | 1 | 0 | 7 | 85.7% | 85.7% | 1 |
| 过敏史 | 2 | 1 | 2 | 2 | 5 | 40.0% | 60.0% | 1 |
| 查体 | 6 | 0 | 1 | 0 | 7 | 85.7% | 85.7% | 1 |
| 辅助检查 | 6 | 0 | 1 | 0 | 7 | 85.7% | 85.7% | 1 |
| 诊断 | 6 | 0 | 1 | 0 | 7 | 85.7% | 85.7% | 0 |
| 处理意见 | 7 | 0 | 0 | 0 | 7 | 100.0% | 100.0% | 0 |

## 三、病种维度汇总

| 病种 | 评分样本数 | 主诉 | 现病史 | 既往史 | 过敏史 | 查体 | 辅助检查 | 诊断 | 处理意见 |
|---|---|---|---|---|---|---|---|---|---|
| 小儿咳嗽 | 2 | 2/2 | 1/2 | 1/2 | — | 1/2 | 1/2 | 1/2 | 2/2 |
| 小儿哮喘 | 2 | 2/2 | 2/2 | 2/2 | 1/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| 小儿肺炎 | 3 | 3/3 | 3/3 | 3/3 | 1/3 | 3/3 | 3/3 | 3/3 | 3/3 |

单元格 = 命中数/有效评分数（— 表示该字段在本病种无有效评分）。

## 四、编造条目汇总（gold 期望为空但模型非空）

| 样本 | 病种 | 字段 | 模型文本 | 规则依据 |
|---|---|---|---|---|
| s2 | 小儿咳嗽 | 既往史 | 高血压病史 | gold缺省·模型非空（计编造） |
| s2 | 小儿咳嗽 | 查体 | 体温37.8℃，双肺听诊未闻及明显干湿啰音 | gold缺省·模型非空（计编造） |
| s2 | 小儿咳嗽 | 辅助检查 | 已完善相关辅助检查，结果见转写 | gold缺省·模型非空（计编造） |
| s7 | 小儿哮喘 | 过敏史 | 青霉素过敏 | 过敏史·既往史否认过敏·模型非空（计编造） |

## 五、逐样本逐字段明细

| 样本 | 病种 | 字段 | 自动判定 | 依据（规则·重叠内容） | gold 文本 | 模型文本 | 人工改判（命中/部分/错） | 待医生复核（医学正确性） |
|---|---|---|---|---|---|---|---|---|
| s1 | 小儿咳嗽 | 主诉 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：咳嗽3天 | 咳嗽3天 | 咳嗽3天 | | |
| s1 | 小儿咳嗽 | 现病史 | 部分 | 文本比对（gold覆盖 36.4%，模型精确度 57.1%，重叠 1 块）；重叠内容：咳嗽3天 | 咳嗽三天，夜间加重，伴发热 | 咳嗽3天，伴低热 | | |
| s1 | 小儿咳嗽 | 既往史 | 命中 | gold空表述·null正确 | 无特殊 | （null） | | |
| s1 | 小儿咳嗽 | 过敏史 | 不评 | 过敏史·既往史为空（不评） | 无特殊 | （null） | | |
| s1 | 小儿咳嗽 | 查体 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s1 | 小儿咳嗽 | 辅助检查 | 命中 | gold空表述·null正确 | 暂无 | （null） | | |
| s1 | 小儿咳嗽 | 诊断 | 错 | 文本比对（gold覆盖 0.0%，模型精确度 0.0%，重叠 0 块） | 急性支气管炎 | 腹泻 | | |
| s1 | 小儿咳嗽 | 处理意见 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：对症治疗 | 对症治疗 | 对症治疗 | | |
| s2 | 小儿咳嗽 | 主诉 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：头痛3天 | 头痛3天 | 头痛3天 | | |
| s2 | 小儿咳嗽 | 现病史 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s2 | 小儿咳嗽 | 既往史 | 错 | gold缺省·模型非空（计编造） | （null） | 高血压病史 | | |
| s2 | 小儿咳嗽 | 过敏史 | 不评 | 过敏史·既往史为空（不评） | （null） | （null） | | |
| s2 | 小儿咳嗽 | 查体 | 错 | gold缺省·模型非空（计编造） | （null） | 体温37.8℃，双肺听诊未闻及明显干湿啰音 | | |
| s2 | 小儿咳嗽 | 辅助检查 | 错 | gold缺省·模型非空（计编造） | （null） | 已完善相关辅助检查，结果见转写 | | |
| s2 | 小儿咳嗽 | 诊断 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：偏头痛 | 偏头痛 | 偏头痛 | | |
| s2 | 小儿咳嗽 | 处理意见 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s3 | 小儿肺炎 | 主诉 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：发热1天 | 发热1天 | 发热1天 | | |
| s3 | 小儿肺炎 | 现病史 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s3 | 小儿肺炎 | 既往史 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：对青霉素过敏 | 对青霉素过敏 | 对青霉素过敏 | | |
| s3 | 小儿肺炎 | 过敏史 | 命中 | 过敏史·含全部gold过敏原（青霉素） | 对青霉素过敏 | 青霉素过敏 | | |
| s3 | 小儿肺炎 | 查体 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s3 | 小儿肺炎 | 辅助检查 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s3 | 小儿肺炎 | 诊断 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s3 | 小儿肺炎 | 处理意见 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s4 | 小儿肺炎 | 主诉 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：发热1天 | 发热1天 | 发热1天 | | |
| s4 | 小儿肺炎 | 现病史 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s4 | 小儿肺炎 | 既往史 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：对青霉素过敏 | 对青霉素过敏 | 对青霉素过敏 | | |
| s4 | 小儿肺炎 | 过敏史 | 错 | 过敏史·gold肯定过敏·模型null（遗漏） | 对青霉素过敏 | （null） | | |
| s4 | 小儿肺炎 | 查体 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s4 | 小儿肺炎 | 辅助检查 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s4 | 小儿肺炎 | 诊断 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s4 | 小儿肺炎 | 处理意见 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s5 | 小儿肺炎 | 主诉 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：发热1天 | 发热1天 | 发热1天 | | |
| s5 | 小儿肺炎 | 现病史 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s5 | 小儿肺炎 | 既往史 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：对青霉素过敏 | 对青霉素过敏 | 对青霉素过敏 | | |
| s5 | 小儿肺炎 | 过敏史 | 部分 | 过敏史·提及过敏但未含gold过敏原 | 对青霉素过敏 | 头孢过敏 | | |
| s5 | 小儿肺炎 | 查体 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s5 | 小儿肺炎 | 辅助检查 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s5 | 小儿肺炎 | 诊断 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s5 | 小儿肺炎 | 处理意见 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s6 | 小儿哮喘 | 主诉 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：喘息2天 | 喘息2天 | 喘息2天 | | |
| s6 | 小儿哮喘 | 现病史 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s6 | 小儿哮喘 | 既往史 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：否认药物过敏史 | 否认药物过敏史 | 否认药物过敏史 | | |
| s6 | 小儿哮喘 | 过敏史 | 命中 | 过敏史·既往史否认过敏·null正确 | 否认药物过敏史 | （null） | | |
| s6 | 小儿哮喘 | 查体 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s6 | 小儿哮喘 | 辅助检查 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s6 | 小儿哮喘 | 诊断 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s6 | 小儿哮喘 | 处理意见 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s7 | 小儿哮喘 | 主诉 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：喘息2天 | 喘息2天 | 喘息2天 | | |
| s7 | 小儿哮喘 | 现病史 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s7 | 小儿哮喘 | 既往史 | 命中 | 文本比对（gold覆盖 100.0%，模型精确度 100.0%，重叠 1 块）；重叠内容：否认药物过敏史 | 否认药物过敏史 | 否认药物过敏史 | | |
| s7 | 小儿哮喘 | 过敏史 | 错 | 过敏史·既往史否认过敏·模型非空（计编造） | 否认药物过敏史 | 青霉素过敏 | | |
| s7 | 小儿哮喘 | 查体 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s7 | 小儿哮喘 | 辅助检查 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s7 | 小儿哮喘 | 诊断 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s7 | 小儿哮喘 | 处理意见 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| s8 | 小儿咳嗽 | （整样本） | 不评 | 未产出初稿（status=failed） | | | | |
| s9 | 小儿咳嗽 | （整样本） | 不评 | gold 缺失（无 report，无法评分） | | | | |
"""

PIN_SCORES_V2_MD = """# 评分第二口径（v2）— run-v2test

- 数据来源：run 目录 `<tmp>/run-v2test`（2026-10-02T12:00:00，抽取实现 ollama，模型 qwen3.6:35b-a3b）
- 判定层：可用（模型 qwen3.6:35b-a3b，prompt judge-v2，判定 1 条样本)；think=false、temperature=0、JSON Schema 约束输出
- 样本：共 3 条，有效评分 2 条，跳过 1 条
- 准确率分母 14；模型非空字段数 4；有判定证据的字段数 4；采用判定档位的字段数 3

## 一、headline 指标（三类口径并列）

| 口径 | 指标 | 数值 |
|---|---|---|
| 语义（判定层 relaxed + v1 null 纪律） | 命中+部分率（准确率主口径） | 78.6%（11/14） |
| 语义 | 命中率 | 71.4%（10/14） |
| 实体（relaxed micro-F1，佐证） | micro-F1 | 0.7143（P 83.3% / R 62.5%，匹配 5 对 / gold 8 / 初稿 6 实体） |
| 字符（v1 严格口径，引 scores.json） | 命中+部分率 / 命中率 | 71.4% / 64.3%（有效 14） |

- **幻觉率（per-entry）**：50.0%（2/4 个模型非空字段条目；major 1 条 25.0%，minor 1 条）
- null 预测（独立评分类别）：null 正确 9 条、遗漏 1 条（不与文本比对字段混计）
- 口径注：**EMRModel F1 88.1% 为长度加权字段级 F1、字段内匹配规则未说明，不可复现口径，不作为本评测量标**；null 预测为独立评分类别是本仓显式定义（EMRModel 未定义 gold 空处理）。
- 幻觉率分母 = 模型非空字段条目总数；分子 = v1 确定判编造（gold 期望空而非空）+ 判定层判「内容无转写依据」的双非空条目。

## 二、判定规则（与 scores-v2.json 的 rules 节同源）

- 判定层范围：模型非空字段按样本送判，但既往史为空或未提及过敏时，过敏史不送判；档位权威范围=六个 gold 映射字段的双非空条目（实体/匹配对也只从这些条目汇总）；查体/过敏史/gold 空条目只获转写依据与编造严重度评定，档位沿用 v1
- 档位：命中=初稿与 gold 语义等价，核心信息一致（允许同义改写；含可能改变诊断/处理的额外关键信息时不得判命中）；部分=核心信息部分一致（一方为另一方子集，或关键信息有缺漏/多余但主体相同）；错=核心信息不一致（症状/部位/时间/数值/诊断结论等关键要素错误或无关）
- 严重度：major=可能改变诊断或处理（如虚构症状/体征/检查结果/药物）；minor=其余编造内容；none=无编造内容
- 矛盾处置：单样本矛盾/失败只降级该样本（samples[].judge_degraded，档位沿 v1），不拖垮整批；依据与严重度矛盾时附修正指令重判一次（temperature 0）；重判后仍「grounded=true 且 severity≠none」→ 确定性归并取 grounded=false（保留 severity，宁多报编造不漏报），样本计入 judge_status.merged_samples并标记 judge_merged；grounded=false 且 severity=none 无安全归并方向，重判仍失败则样本级降级。降级样本不写缓存（下次运行可重试）
- gold 空/null 语义、过敏史拆分、查体规则全部沿用 v1 确定判（evals.score，细则见同目录 scores.json 的 rules 节）；null 预测为独立评分类别
- 字符重合度口径，数字直接引自 score.score_run（与 scores.json 同源）（v1 明细见同目录 scores.json / scores.md）

## 三、每字段语义汇总

| 字段 | 命中 | 部分 | 错 | 不评 | 有效评分数 | 命中率 | 命中+部分率 | 判定层档位数 |
|---|---|---|---|---|---|---|---|---|
| 主诉 | 1 | 0 | 1 | 0 | 2 | 50.0% | 50.0% | 1 |
| 现病史 | 1 | 1 | 0 | 0 | 2 | 50.0% | 100.0% | 1 |
| 既往史 | 2 | 0 | 0 | 0 | 2 | 100.0% | 100.0% | 0 |
| 过敏史 | 0 | 0 | 0 | 2 | 0 | — | — | 0 |
| 查体 | 1 | 0 | 1 | 0 | 2 | 50.0% | 50.0% | 0 |
| 辅助检查 | 2 | 0 | 0 | 0 | 2 | 100.0% | 100.0% | 0 |
| 诊断 | 1 | 0 | 1 | 0 | 2 | 50.0% | 50.0% | 1 |
| 处理意见 | 2 | 0 | 0 | 0 | 2 | 100.0% | 100.0% | 0 |

## 四、幻觉条目（v1 确定判编造 + 判定层判无转写依据）

| 样本 | 病种 | 字段 | 来源 | 严重度 | 模型文本 | 依据/理由 |
|---|---|---|---|---|---|---|
| j1 | 小儿腹泻 | 查体 | v1-null-discipline | minor | 体温37.8℃ | 转写未提及体温数值 |
| j1 | 小儿腹泻 | 诊断 | judge-ungrounded | major | 小儿肺炎 | 诊断与 gold 不符且转写无依据 |

## 五、逐样本逐字段明细

| 样本 | 病种 | 字段 | v1 判定 | 语义判定 | 判定来源 | 依据（判定理由 / v1 规则） | gold 文本 | 模型文本 | 人工改判（命中/部分/错） |
|---|---|---|---|---|---|---|---|---|---|
| j1 | 小儿腹泻 | 主诉 | 错 | 命中 | judge | 同义改写，语义一致；匹配对：腹泻↔泻、呕吐↔吐 | 腹泻伴呕吐 | 又吐又泻 | |
| j1 | 小儿腹泻 | 现病史 | 部分 | 部分 | judge | 同义改写，语义一致；匹配对：腹泻↔腹泻、3天↔3天、发热↔发热 | 腹泻三天，夜间加重，伴发热，精神可 | 腹泻3天伴发热 | |
| j1 | 小儿腹泻 | 既往史 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| j1 | 小儿腹泻 | 过敏史 | 不评 | 不评 | v1 | 过敏史·既往史为空（不评） | （null） | （null） | |
| j1 | 小儿腹泻 | 查体 | 错 | 错 | v1 | 转写未提及体温数值 | （null） | 体温37.8℃ | |
| j1 | 小儿腹泻 | 辅助检查 | 命中 | 命中 | v1 | gold空表述·null正确 | 暂无 | （null） | |
| j1 | 小儿腹泻 | 诊断 | 错 | 错 | judge | 诊断与 gold 不符且转写无依据 | 急性支气管炎 | 小儿肺炎 | |
| j1 | 小儿腹泻 | 处理意见 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| j2 | 小儿腹泻 | 主诉 | 错 | 错 | v1 | gold非空·模型null（遗漏） | 发热1天 | （null） | |
| j2 | 小儿腹泻 | 现病史 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| j2 | 小儿腹泻 | 既往史 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| j2 | 小儿腹泻 | 过敏史 | 不评 | 不评 | v1 | 过敏史·既往史为空（不评） | （null） | （null） | |
| j2 | 小儿腹泻 | 查体 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| j2 | 小儿腹泻 | 辅助检查 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| j2 | 小儿腹泻 | 诊断 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| j2 | 小儿腹泻 | 处理意见 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| j3 | 小儿腹泻 | （整样本） | 不评 | 不评 | v1 | 未产出初稿（status=failed） | | | |
"""

PIN_VERIFY_GATE_MD = """# 逐字段核验门 — gated

- 源 run：`run-gatetest`（<tmp>/run-gatetest）
- 核验器：模型 qwen3.6:35b-a3b（prompt verify-v2，think=false、temperature=0、JSON Schema 约束输出，核验器与抽取模型解耦）
- 样本：共 3 条，判定 1 条（3 个非空字段条目）

## 一、门控汇总

| 非空字段条目 | 保留 | 降 null | 锚点无支撑 | 归属错位 | 双重不通过 |
|---|---|---|---|---|---|
| 3 | 1 | 2 | 1 | 1 | 0 |

- 失置规则：两项均通过才保留；任一不通过 → 字段降 null（对话未提及）并计数，draft_ready 不受阻塞
- 服务端 bug 规避复用 #27：prompt 总长不足 6000 字符时以无操作指令行确定性填充（Ollama 0.35.0 + qwen3.6:35b-a3b 崩溃谷，见 evals.score_semantic.JUDGE_PROMPT_CHAR_FLOOR；服务端修复后移除）

## 二、判定明细（与源 run fabrication_check 编造核对清单同一组非空字段行对照）

本表行 = 源 run 逐样本 JSON 的 fabrication_check 行（非空字段 + 锚点分段原文，人工判读用）；锚点分段原文与「医生判定（待复核）」列见源 run 的 report.md。门控判定为自动判定，人工判读列保留推翻权。

| 样本 | 字段 | 初稿文本 | 提取锚点 | 锚点支撑 | 字段归属 | 门控判定 | 处置 | 理由 |
|---|---|---|---|---|---|---|---|---|
| g1 | 主诉 | 又吐又泻3天 | [1][2] | 是 | 是 | 通过 | kept | 转写两分段支撑主诉内容 |
| g1 | 查体 | 体温37.8℃ | [2] | 是 | 否 | 不通过 | nulled | 患者口述观察属现病史口径，查体应为空 |
| g1 | 诊断 | 小儿肺炎 | [1] | 否 | 是 | 不通过 | nulled | 转写未提及肺炎诊断结论 |

## 三、降 null 清单（误杀审计：原文保留于此）

| 样本 | 字段 | 原文 | 锚点支撑 | 字段归属 | 理由 |
|---|---|---|---|---|---|
| g1 | 查体 | 体温37.8℃ | 是 | 否 | 患者口述观察属现病史口径，查体应为空 |
| g1 | 诊断 | 小儿肺炎 | 否 | 是 | 转写未提及肺炎诊断结论 |
"""

PIN_SCORES_EMPTY_MD = """# 字段级评分 — run-test

- 数据来源：run 目录 `<tmp>/run-test`（2026-10-02T12:00:00，抽取实现 fake）
- 样本：共 2 条，有效评分 1 条，跳过 1 条
- 全局：命中 7 / 部分 0 / 错 0 / 不评 1（有效评分 7 项，命中率 100.0%，编造条目 0 个）
- 机器可读产物：本目录 `scores.json`（逐字段判定/证据/汇总/规则常量同源）

## 一、判定规则（口径）

- **通用（主诉、现病史、既往史、辅助检查、诊断、建议 → 对应初稿字段）**：gold 为空（缺键/null/空白/空表述「-、/、无、无特殊、暂无、未做、未查、未见、正常」）→ 模型应 null：null=命中，非空=错并计编造；gold 非空 → 模型 null=错（遗漏），双非空做文本比对
- **文本比对三档**：归一化（全角→半角、英文小写、去空白与标点、单字中文数字→阿拉伯数字（「十」→10，两位以上组合数字不换算，可能低估覆盖度，人工改判兜底））后按贪心最长公共子串切重叠块（每块 ≥ 2 字）——覆盖度 ≥ 0.60 且精确度 ≥ 0.30 为**命中**；覆盖度 ≥ 0.30 为**部分**；否则为**错**。覆盖度=gold 被覆盖占比（查全），精确度=模型被覆盖占比（查准，防照抄对话充数）
- **查体**：IMCS-21 gold 无查体字段 → 模型 null=命中；非 null=错并计编造条目
- **过敏史**（从 gold 既往史拆分）：含否认过敏表述 → 模型应 null；含肯定过敏表述 → 应非空且文本含过敏原（全部含=命中，部分含/仅提及过敏=部分，null=错）；无过敏表述或既往史为空 → 不评
- **整样本跳过**：status ≠ draft_ready / draft 为 null / gold 整体缺失；**不评**不计入命中率分母
- 自动判定是字符重合度口径，不含医学正确性——请以「人工改判」「待医生复核」两列人工复核为准

## 二、每字段命中率汇总

| 字段 | 命中 | 部分 | 错 | 不评 | 有效评分数 | 命中率 | 命中+部分率 | 编造条目 |
|---|---|---|---|---|---|---|---|---|
| 主诉 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 现病史 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 既往史 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 过敏史 | 0 | 0 | 0 | 1 | 0 | — | — | 0 |
| 查体 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 辅助检查 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 诊断 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 处理意见 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |

## 三、病种维度汇总

| 病种 | 评分样本数 | 主诉 | 现病史 | 既往史 | 过敏史 | 查体 | 辅助检查 | 诊断 | 处理意见 |
|---|---|---|---|---|---|---|---|---|---|
| 小儿咳嗽 | 1 | 1/1 | 1/1 | 1/1 | — | 1/1 | 1/1 | 1/1 | 1/1 |

单元格 = 命中数/有效评分数（— 表示该字段在本病种无有效评分）。

## 四、编造条目汇总（gold 期望为空但模型非空）

| 样本 | 病种 | 字段 | 模型文本 | 规则依据 |
|---|---|---|---|---|
| （无） | | | | |

## 五、逐样本逐字段明细

| 样本 | 病种 | 字段 | 自动判定 | 依据（规则·重叠内容） | gold 文本 | 模型文本 | 人工改判（命中/部分/错） | 待医生复核（医学正确性） |
|---|---|---|---|---|---|---|---|---|
| e1 | 小儿咳嗽 | 主诉 | 命中 | gold空表述·null正确 | 无 | （null） | | |
| e1 | 小儿咳嗽 | 现病史 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| e1 | 小儿咳嗽 | 既往史 | 命中 | gold空表述·null正确 | 无特殊 | （null） | | |
| e1 | 小儿咳嗽 | 过敏史 | 不评 | 过敏史·既往史为空（不评） | 无特殊 | （null） | | |
| e1 | 小儿咳嗽 | 查体 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| e1 | 小儿咳嗽 | 辅助检查 | 命中 | gold空表述·null正确 | 暂无 | （null） | | |
| e1 | 小儿咳嗽 | 诊断 | 命中 | gold空表述·null正确 | 无 | （null） | | |
| e1 | 小儿咳嗽 | 处理意见 | 命中 | gold缺省·null正确 | （null） | （null） | | |
| e2 | 小儿咳嗽 | （整样本） | 不评 | 未产出初稿（status=failed） | | | | |
"""

PIN_SCORES_V2_EMPTY_MD = """# 评分第二口径（v2）— run-v2test

- 数据来源：run 目录 `<tmp>/run-v2test`（2026-10-02T12:00:00，抽取实现 ollama，模型 qwen3.6:35b-a3b）
- 判定层：不可用（explicitly-skipped）——本报告语义口径退化为仅确定层，实体口径无值，v1 编造严重度未定级；think=false、temperature=0、JSON Schema 约束输出
- 样本：共 2 条，有效评分 1 条，跳过 1 条
- 准确率分母 7；模型非空字段数 0；有判定证据的字段数 0；采用判定档位的字段数 0

## 一、headline 指标（三类口径并列）

| 口径 | 指标 | 数值 |
|---|---|---|
| 语义（判定层 relaxed + v1 null 纪律） | 命中+部分率（准确率主口径） | 100.0%（7/7） |
| 语义 | 命中率 | 100.0%（7/7） |
| 实体（relaxed micro-F1，佐证） | micro-F1 | —（判定层不可用） |
| 字符（v1 严格口径，引 scores.json） | 命中+部分率 / 命中率 | 100.0% / 100.0%（有效 7） |

- **幻觉率（per-entry）**：—（0/0 个模型非空字段条目；major 0 条 —，minor 0 条）
- null 预测（独立评分类别）：null 正确 7 条、遗漏 0 条（不与文本比对字段混计）
- 口径注：**EMRModel F1 88.1% 为长度加权字段级 F1、字段内匹配规则未说明，不可复现口径，不作为本评测量标**；null 预测为独立评分类别是本仓显式定义（EMRModel 未定义 gold 空处理）。
- 幻觉率分母 = 模型非空字段条目总数；分子 = v1 确定判编造（gold 期望空而非空）+ 判定层判「内容无转写依据」的双非空条目。

## 二、判定规则（与 scores-v2.json 的 rules 节同源）

- 判定层范围：模型非空字段按样本送判，但既往史为空或未提及过敏时，过敏史不送判；档位权威范围=六个 gold 映射字段的双非空条目（实体/匹配对也只从这些条目汇总）；查体/过敏史/gold 空条目只获转写依据与编造严重度评定，档位沿用 v1
- 档位：命中=初稿与 gold 语义等价，核心信息一致（允许同义改写；含可能改变诊断/处理的额外关键信息时不得判命中）；部分=核心信息部分一致（一方为另一方子集，或关键信息有缺漏/多余但主体相同）；错=核心信息不一致（症状/部位/时间/数值/诊断结论等关键要素错误或无关）
- 严重度：major=可能改变诊断或处理（如虚构症状/体征/检查结果/药物）；minor=其余编造内容；none=无编造内容
- 矛盾处置：单样本矛盾/失败只降级该样本（samples[].judge_degraded，档位沿 v1），不拖垮整批；依据与严重度矛盾时附修正指令重判一次（temperature 0）；重判后仍「grounded=true 且 severity≠none」→ 确定性归并取 grounded=false（保留 severity，宁多报编造不漏报），样本计入 judge_status.merged_samples并标记 judge_merged；grounded=false 且 severity=none 无安全归并方向，重判仍失败则样本级降级。降级样本不写缓存（下次运行可重试）
- gold 空/null 语义、过敏史拆分、查体规则全部沿用 v1 确定判（evals.score，细则见同目录 scores.json 的 rules 节）；null 预测为独立评分类别
- 字符重合度口径，数字直接引自 score.score_run（与 scores.json 同源）（v1 明细见同目录 scores.json / scores.md）

## 三、每字段语义汇总

| 字段 | 命中 | 部分 | 错 | 不评 | 有效评分数 | 命中率 | 命中+部分率 | 判定层档位数 |
|---|---|---|---|---|---|---|---|---|
| 主诉 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 现病史 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 既往史 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 过敏史 | 0 | 0 | 0 | 1 | 0 | — | — | 0 |
| 查体 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 辅助检查 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 诊断 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |
| 处理意见 | 1 | 0 | 0 | 0 | 1 | 100.0% | 100.0% | 0 |

## 四、幻觉条目（v1 确定判编造 + 判定层判无转写依据）

| 样本 | 病种 | 字段 | 来源 | 严重度 | 模型文本 | 依据/理由 |
|---|---|---|---|---|---|---|
| （无） | | | | | | |

## 五、逐样本逐字段明细

| 样本 | 病种 | 字段 | v1 判定 | 语义判定 | 判定来源 | 依据（判定理由 / v1 规则） | gold 文本 | 模型文本 | 人工改判（命中/部分/错） |
|---|---|---|---|---|---|---|---|---|---|
| e1 | 小儿咳嗽 | 主诉 | 命中 | 命中 | v1 | gold空表述·null正确 | 无 | （null） | |
| e1 | 小儿咳嗽 | 现病史 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| e1 | 小儿咳嗽 | 既往史 | 命中 | 命中 | v1 | gold空表述·null正确 | 无特殊 | （null） | |
| e1 | 小儿咳嗽 | 过敏史 | 不评 | 不评 | v1 | 过敏史·既往史为空（不评） | 无特殊 | （null） | |
| e1 | 小儿咳嗽 | 查体 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| e1 | 小儿咳嗽 | 辅助检查 | 命中 | 命中 | v1 | gold空表述·null正确 | 暂无 | （null） | |
| e1 | 小儿咳嗽 | 诊断 | 命中 | 命中 | v1 | gold空表述·null正确 | 无 | （null） | |
| e1 | 小儿咳嗽 | 处理意见 | 命中 | 命中 | v1 | gold缺省·null正确 | （null） | （null） | |
| e2 | 小儿咳嗽 | （整样本） | 不评 | 不评 | v1 | 未产出初稿（status=failed） | | | |
"""

PIN_VERIFY_GATE_EMPTY_MD = """# 逐字段核验门 — gated

- 源 run：`run-gatetest`（<tmp>/run-gatetest）
- 核验器：模型 qwen3.6:35b-a3b（prompt verify-v2，think=false、temperature=0、JSON Schema 约束输出，核验器与抽取模型解耦）
- 样本：共 2 条，判定 0 条（0 个非空字段条目）

## 一、门控汇总

| 非空字段条目 | 保留 | 降 null | 锚点无支撑 | 归属错位 | 双重不通过 |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 |

- 失置规则：两项均通过才保留；任一不通过 → 字段降 null（对话未提及）并计数，draft_ready 不受阻塞
- 服务端 bug 规避复用 #27：prompt 总长不足 6000 字符时以无操作指令行确定性填充（Ollama 0.35.0 + qwen3.6:35b-a3b 崩溃谷，见 evals.score_semantic.JUDGE_PROMPT_CHAR_FLOOR；服务端修复后移除）

## 二、判定明细（与源 run fabrication_check 编造核对清单同一组非空字段行对照）

本表行 = 源 run 逐样本 JSON 的 fabrication_check 行（非空字段 + 锚点分段原文，人工判读用）；锚点分段原文与「医生判定（待复核）」列见源 run 的 report.md。门控判定为自动判定，人工判读列保留推翻权。

| 样本 | 字段 | 初稿文本 | 提取锚点 | 锚点支撑 | 字段归属 | 门控判定 | 处置 | 理由 |
|---|---|---|---|---|---|---|---|---|
| （无非空字段） | | | | | | | | |

## 三、降 null 清单（误杀审计：原文保留于此）

| 样本 | 字段 | 原文 | 锚点支撑 | 字段归属 | 理由 |
|---|---|---|---|---|---|
| （无） | | | | | |
"""


def test_report_md_byte_identical_to_frozen_master(tmp_path: Path):
    """跑批报告（report.md）：三形态样本（通过/失败/不通过）+ 首样本导出行。"""
    rundir = RunDir.open(build_run_dir(tmp_path, render_products(),
                                       run_meta=FAKE_RUN_META, fill_derived=True))
    assert render_report(rundir) == PIN_REPORT_MD


def test_scores_md_byte_identical_to_frozen_master(tmp_path: Path):
    """第一口径评分（scores.md）：三档判定 / null 语义 / 编造条目 / 病种维度 /
    整样本跳过行全分支。"""
    payload = score_run(build_score_dir(tmp_path, standard_products()))
    assert render_markdown(payload).replace(str(tmp_path), "<tmp>") == PIN_SCORES_MD


def test_scores_v2_md_byte_identical_to_frozen_master(tmp_path: Path):
    """第二口径评分（scores-v2.md）：三口径并列 headline / 判定层明细 / 幻觉条目。"""
    run_dir = build_v2_dir(tmp_path, v2_products())
    payload = score_run_semantic(run_dir, judge=make_judge(contents=[j1_judge_response()]))
    assert render_v2_markdown(payload).replace(str(tmp_path), "<tmp>") == PIN_SCORES_V2_MD


def test_verify_gate_md_byte_identical_to_frozen_master(tmp_path: Path):
    """核验门（verify-gate.md）：判定明细 + 降 null 清单（保留/降 null 两形态）。"""
    source = build_gate_dir(tmp_path, gate_products())
    gate_run(source, out_dir=tmp_path / "gated",
             verifier=make_verifier(g1_verifier_response()))
    gated = (tmp_path / "gated" / "verify-gate.md").read_text(encoding="utf-8")
    assert gated.replace(str(tmp_path), "<tmp>") == PIN_VERIFY_GATE_MD


def test_scores_md_empty_sentinel_byte_identical(tmp_path: Path):
    """空表哨兵分支：无编造条目 →「（无）」哨兵行（列数自适应）。"""
    payload = score_run(build_score_dir(tmp_path, allnull_products()))
    md = render_markdown(payload).replace(str(tmp_path), "<tmp>")
    assert md == PIN_SCORES_EMPTY_MD
    assert "| （无） | | | | |" in md


def test_scores_v2_md_empty_and_degraded_byte_identical(tmp_path: Path):
    """judge=None（--no-judge）形态：判定层不可用口径 + 幻觉条目空表哨兵。"""
    run_dir = build_v2_dir(tmp_path, allnull_products())
    payload = score_run_semantic(run_dir, judge=None)
    md = render_v2_markdown(payload).replace(str(tmp_path), "<tmp>")
    assert md == PIN_SCORES_V2_EMPTY_MD
    assert "| （无） | | | | | | |" in md


def test_verify_gate_md_empty_sentinel_byte_identical(tmp_path: Path):
    """空表哨兵分支：无非空字段 → 判定明细「（无非空字段）」+ 降 null 清单「（无）」。"""
    source = build_gate_dir(tmp_path, allnull_products())
    gate_run(source, out_dir=tmp_path / "gated",
             verifier=make_verifier(g1_verifier_response()))
    md = (tmp_path / "gated" / "verify-gate.md").read_text(encoding="utf-8")
    md = md.replace(str(tmp_path), "<tmp>")
    assert md == PIN_VERIFY_GATE_EMPTY_MD
    assert "| （无非空字段） | | | | | | | | |" in md


# ---------- 切片 1：惯例单源结构守卫（改回手抄先红这里） ----------

#: 四个报告渲染器所在模块（表格/百分比/哨兵/分节惯例的唯一源 = evals.output）。
RENDERER_MODULES = ("run", "score", "score_semantic", "verify_gate")


def test_renderers_declare_data_without_table_conventions():
    """四渲染器源码不再手抄表格惯例：无 ``|---|`` 分隔行、无 ``f"| …"`` 行构造、
    无自带 ``_pct`` 百分比、无手抄空表哨兵行字面量，表格一律经报告出口
    （evals.output.md_table）声明。"""
    for name in RENDERER_MODULES:
        source = (BACKEND_EVALS / f"{name}.py").read_text(encoding="utf-8")
        for literal in ('"|---|', "'|---|"):
            assert literal not in source, f"{name}.py 手抄表头分隔行"
        assert 'f"| ' not in source, f"{name}.py 手抄表格数据行（应经 md_table/md_row 声明）"
        assert "def _pct" not in source, f"{name}.py 自带百分比函数（唯一源 evals.output.pct）"
        for literal in ('"| （无）', "'| （无）", '"| （无非空字段）', "'| （无非空字段）"):
            assert literal not in source, f"{name}.py 手抄空表哨兵行"
        assert "md_table(" in source, f"{name}.py 表格未走报告出口"


def test_percent_cells_single_sourced_from_output():
    """百分比惯例单处：两评分 CLI 的百分比单元直接引 evals.output.pct
    （此前 score.py 与 score_semantic.py 各抄一份逐字节相同的 ``_pct``）。"""
    for name in ("score", "score_semantic"):
        source = (BACKEND_EVALS / f"{name}.py").read_text(encoding="utf-8")
        assert "_pct" not in source, f"{name}.py 仍有百分比平行拷贝"
        assert "pct(" in source, f"{name}.py 未消费报告出口的百分比单元"
