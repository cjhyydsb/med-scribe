# 提高病历抽取准确率 / 降低编造:近期文献方法综述(2026-10)

> 来源说明:两路并行文献检索(提准 / 降编造,2024–2026 顶刊顶会 + 高引预印本)
> 的调研沉淀。检索由子代理完成;**npj Digital Medicine 2025 三条关键机制引文、
> MiniCheck 摘要、arXiv 2508.06504 摘要已人工回原文核验**(核验项在文中标注),
> 其余条目以子代理回链为准,未逐条复核。目的:为 #23(评分第二口径)、
> #24(时延-质量权衡)及后续提准/降编造票提供依据;现状基线数字见
> `bench-run-2026-10-02.md`(35B v3:命中 40.7%/命中+部分 67.9%/编造 2 条/
> 契约违规 0)。
> 约束回顾:ADR-0001 全本地部署(云 API 出局)、ADR-0004 禁止编造(未提及即
> null)、ADR-0006 双档本地模型;时延预算敏感(35B 单次抽取 ~55s)。

## 〇、结论速览

| 优先级 | 方法 | 证据(venue/年) | 对症的本仓失效模式 | 推理成本 |
|---|---|---|---|---|
| P0 | 检索式动态 few-shot 样例 | arXiv 预印本 2025(+7.3% F1) | 全字段归纳质量 | 0(仅加长 prompt) |
| P0 | 评分第二口径(语义/实体级/本地 LLM-judge) | npj Dig Med 2025、JAMIA 2024 | 字符重合度系统性低估 | 0(离线) |
| P1 | 逐字段核验门(entailment+归属口径) | EMNLP 2024 MiniCheck、AIS | 编造=字段归属分歧(0014/0020) | +1 轻量 pass |
| P1 | 维持思考开启、反对拆解式抽取 | npj Dig Med 2025(已核验) | think-off 填空(#19 发现) | 0(现状即如此) |
| P2 | LoRA/拒答感知微调(中文) | npj Dig Med 2025、EMRModel 2025、NAACL 2024 | 全指标天花板 + null 纪律 | 训练一次,推理不变 |
| 暂缓 | k 投票、CAD/DoLa、语义熵 | ACL 2024 等 | — | k× 时延或需 logit 访问 |

## 一、降低编造(最对症:本仓 2 条编造均为「真实信息放错字段口径」)

### 1.1 结构化 prompt + 显式「未提及即 unknown/null」指令 —— 已在做,且被顶刊验证

[npj Digital Medicine 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12075489)
(12,999 句 GPT-4 生成病历笔记、50 名医生评审、PriMock 问诊转写):结构化
prompt 改造(含「信息缺失输出 unknown」指令)**major 编造 4→1(-75%)、
major 遗漏 24→10(-58%)**;function calling/JSON 输出 + 迭代精修把 major
遗漏 61→0。(三条引文已人工核验原文)。
**对本仓**:v3 prompt 的「未提及一律 null」+ format=schema 正是该配置,查体
20/20(null 纪律)与 60+77 次零 schema 违规是同一结论的本地复现。继续做的
方向是把字段口径写成更细的判定规则(现病史 vs 既往史的时间分界、「建议做的
检查」归处理意见),这正是 0014/0020 两条编造的病灶。

### 1.2 反面教训:拆解式 CoT(atomise-then-fill)显著加剧编造 —— 反对任务拆解

同上 npj 论文:**要求模型先从转写抽取事实原子再填模板,major 编造 4→25、
major 遗漏 24→47**(已核验原文引文)。叠加 #19 的单样本发现(关 thinking 后
8B 把留空的既往史/过敏史填满,4/4),两条独立证据指向同一结论:
**#24 想靠关 thinking 提速,必须以全批编造数不恶化为门槛**;同理「先分字段
抽取再合并」的流水线拆解也不宜采用。佐证:思考型推理放大幻觉的效应是
训练依赖的([Apple 2025](https://arxiv.org/abs/2505.23646)),非普适,但
方向上约束式推理减少幻觉。

### 1.3 逐字段核验门:entailment 判定 + AIS 归因框架 —— 直接对症字段归属编造

- [MiniCheck,EMNLP 2024](https://arxiv.org/abs/2404.10774)(摘要已核验):
  770M(Flan-T5)小模型做「claim 是否被 document 支撑」判定,达 GPT-4 级
  事实核查精度、成本低 ~400×。**英文训练,中文迁移未证实**——本仓替代:
  用本地 qwen(8B 即可)作 entailment 判定器,一次批量 pass 对 8 字段
  「字段文本 vs 锚点分段原文」逐对判定,不支撑者降 null。
- [AIS(Computational Linguistics 2023)](https://aclanthology.org/2023.cl-4.2)/
  [AutoAIS](https://arxiv.org/abs/2305.06311):把本仓 anchor_segment_ids 正是
  「引用」,可按 citation precision/recall 量化归因质量;
  [AttributionBench 2024](https://arxiv.org/abs/2402.15089) 警示自动归因
  判定器须在小金标集上先自校准。
- 临床域警示:[ACIBench 幻觉标注 2025](https://arxiv.org/abs/2506.00448):
  通用幻觉检测器迁移到临床摘要**效果差**,须在本仓数据上校准;细粒度
  (字段/锚点级)核验优于整篇核验([JAMIA 系 meta-eval](https://pubmed.ncbi.nlm.nih.gov/39350919))。
- 自我修正无外部反馈常无效([ICLR 2024](https://arxiv.org/abs/2310.01798));
  锚点核验恰是「外部反馈」,[Med-HEAL 2026](https://arxiv.org/html/2606.01301v1)
  亦证自评与外部核验组合最优。

**落地形态(P1)**:抽取后加一个 8B 判定 pass(逐字段:文本是否被锚点支撑
+ 是否符合字段口径),失败字段降 null 并计数——机制上就是把现有
`fabrication_check` 从「人工判读清单」升级为「自动门」。时延代价 ~10s(8B),
可先在 20 条全批 A/B 验证增益再决定是否产品化。

### 1.4 拒答感知微调(R-Tuning)—— null 填充的原则性修复,归入训练轨道

[NAACL 2024](https://aclanthology.org/2024.naacl-long.394):对「知识外」样本
显式训练「我不知道」,已知问题准确率**同时**上升。对症 think-off 填空类
失效,但需训练数据与 GPU(P2)。

### 1.5 解码级方法:短期不可行(记录结论防重调研)

CAD([NAACL 2024](https://aclanthology.org/2024.naacl-short.69))需双前向
logit 对比、DoLa([ICLR 2024](https://arxiv.org/abs/2309.03883))需层间
对比、语义熵([Nature 2024](https://www.nature.com/articles/s41586-024-07421-0))
需多样本聚类——Ollama API 均不暴露所需访问,须 vLLM 自建推理栈才能做,
超出当前架构,暂缓。

## 二、提高准确率(对症:现病史 1/20、处理意见 3/20、同义改写误判)

### 2.1 检索式动态 few-shot(P0,近零成本)

[arXiv 2508.06504(预印本 2025,无正式 venue,摘要已核验)]
(https://arxiv.org/abs/2508.06504):结构化 prompt 使医学信息抽取 F1
+11~12%(GPT-4/GPT-3.5/Llama3-70B);**按实例检索相似已标注样例**
(TF-IDF/SBERT)比静态样例再 +7.3%(5-shot)。本仓现 prompt 零 few-shot,
是显着的空白。中文侧用 BGE/中文 SBERT 检索即可。
**数据边界**:IMCS-21 样例文本按 ADR-0009 只能运行时从 gitignored 数据目录
加载,不得硬编码进仓库代码;样例的 assistant 回复须严格符合契约 schema。

### 2.2 评分第二口径(P0,离线零成本,#23 的方法菜单)

- **实体级 F1**(i2b2/n2c2 传统,[JAMIA 2024](https://academic.oup.com/jamia/article/31/9/1812/7590607)):
  以医学实体(药名/症状/检查)集合比对取代字符重合度,天然免疫
  「呼吸偏快 vs 呼吸急促」「大便 vs 粪便常规」类同义改写误判。
- **语义相似度**:BERTScore + 中文医学语料嵌入(ROUGE-SEM 思路,
  [ESWA 2024](https://www.sciencedirect.com/science/article/abs/pii/S0957417423018663));
  临床加权 BERTScore([ClinicalNLP@ACL 2023](https://aclanthology.org/2023.clinicalnlp-1.1.pdf))。
- **本地 LLM-as-judge**:[npj Dig Med 2025](https://www.nature.com/articles/s41746-025-02005-2)
  报告 LLM 评审与医生 ICC 0.818(GPT-o3-mini 5-shot;云 judge 违反 ADR-0001,
  **协议可移植**:qwen3.6:35b 本地同协议跑,先在小金标集对齐人工改判列)。
- 定位:自动口径只作相对比较的现状不变,第二口径用于纠偏 + 为 #24 等
  决策提供更可信的差值。

### 2.3 gold 风格口径进 prompt(谨慎,受 ADR-0004 约束)

[JAMIA 2025](https://academic.oup.com/jamia/article-pdf/33/9/1735/68556722/ocag084.pdf):
把标注指南蒸馏进 prompt 可提升临床 NER。对症本仓「gold 极简 vs 套话」两端
(0011 建议字段两字、0001 现病史含转写没有的阴性套话)。**边界**:只能校准
「可从转写归纳的表达风格」(短句收尾、顿号分隔、病名不展开),不得为贴近
gold 而输出转写中不存在的阴性症状(ADR-0004 红线;bench 已知此类不可达)。

### 2.4 格式约束的隐性代价(低优先,记录)

[EMNLP 2024 Industry](https://arxiv.org/abs/2408.02442):严格 JSON 约束对
推理密集任务有实质伤害(GSM8K 76.6→29.87),抽取/分类类伤害小得多。本仓
现病史是最「生成密集」的字段——若 2.1/2.3 后仍弱,可试「自由文本草稿 →
结构化二次过」(+1 pass,55s 基础上再加,需 #24 权衡)。契约层(grammar)
本身无罪:njp 2025 显示 JSON+null 指令组合是最安全配置,与 77 次零违规一致。

### 2.5 LoRA 微调(最大潜力,中期,P2)

- [QLoRA 8B 生成笔记,npj Dig Med 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC13232911):
  Llama-3-8B + QLoRA(r=64)即达医生评分 4.72/5;**数据增强(回译)反而
  有害**;3B 明显掉队——8B 是本地微调的甜点位。
- [EMRModel,arXiv 2025](https://arxiv.org/abs/2504.16448)(中文问诊对话→
  结构化 EMR,LoRA+代码式 prompt,F1 88.1%、+49.5%;规模与底座细节未证实):
  与本仓任务同构的最近邻证据。
- 小数据即可撬动([arXiv 2503.21349](https://arxiv.org/html/2503.21349v1)):
  医学 NER 上微调小模型可追平大模型。
- 中文底座:[HuatuoGPT-II,AAAI 2024](https://arxiv.org/abs/2311.09774)
  (Qwen 底座,许可干净)。
- **前置条件**:训练对(对话→gold)可从 IMCS-21 dev 扩样生成(运行时产物,
  gitignored),但「用基准数据微调的模型再回评该基准」有过拟合嫌疑,需留出
  测试集;GPU 时长走 AutoDL。真录音接入后以真实问诊对齐才是终局(ADR-0006)。

### 2.6 暂缓:k 投票与温度

self-consistency 在 temperature 0 退化为同一输出;Self-Para-Consistency
([Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.842.pdf))
改写输入制造多样性可破,但 k× 时延与 #24 目标直接冲突,且
[PLOS Dig Health 2025](https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0001182)
显示收益任务依赖。除非时延预算翻倍,否则不取。

## 三、落地路径建议(候选票,未开)

1. **动态 few-shot 载具**(P0):evals 侧先验证——prompt 加 1~2 个检索样例
   重跑 20 条,看命中/编造变化;有增益再进产品 prompt。样例从 gitignored
   数据目录运行时加载。
2. **#23 充实**:方法菜单定实体级 F1(中文医学 NER 或 LLM 抽实体)+ 本地
   judge 双口径,人工改判列作对齐锚。
3. **逐字段核验门**(P1):`fabrication_check` 自动化 A/B;与 #24 联动
   (若核验门能兜住编造,think-off 提速的安全门槛即满足一半)。
4. **#24 输入补强**:npj atomisation 证据 + #19 单样本证据,把「关 thinking
   须全批编造数不恶化」写成验收线。
5. **LoRA 轨道**(P2):单开调研票(数据构造/留出集/GPU 预算),不与上列混做。

## 附:来源索引

- npj Dig Med 2025 临床安全框架(12,999 句;75%/58%/4→25/61→0,已核验):
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12075489 (DOI 10.1038/s41746-025-01670-7)
- MiniCheck,EMNLP 2024(GPT-4 级核查,400× 降本,摘要已核验):
  https://arxiv.org/abs/2404.10774
- 动态样例检索,arXiv 2025 预印本(结构化 +11~12%、检索 +7.3%,摘要已核验;
  无正式 venue):https://arxiv.org/abs/2508.06504
- LLM-as-judge 医生对齐(ICC 0.818):https://www.nature.com/articles/s41746-025-02005-2
- 临床 NER prompting 上限(fine-tune 仍占优;实体级 F1 传统):
  https://academic.oup.com/jamia/article/31/9/1812/7590607
- 标注指南进 prompt(JAMIA 2025):https://academic.oup.com/jamia/article-pdf/33/9/1735/68556722/ocag084.pdf
- 格式约束代价(EMNLP 2024 Industry):https://arxiv.org/abs/2408.02442
- QLoRA 8B 病历生成(npj Dig Med 2025,回译增强有害):
  https://pmc.ncbi.nlm.nih.gov/articles/PMC13232911
- EMRModel 中文对话→EMR(LoRA,F1 88.1,细节未证实):https://arxiv.org/abs/2504.16448
- 小数据微调足够:https://arxiv.org/html/2503.21349v1
- HuatuoGPT-II(AAAI 2024,Qwen 底座):https://arxiv.org/abs/2311.09774
- R-Tuning 拒答感知训练(NAACL 2024):https://aclanthology.org/2024.naacl-long.394
- AIS 归因框架:https://aclanthology.org/2023.cl-4.2 ;AutoAIS:
  https://arxiv.org/abs/2305.06311 ;AttributionBench:https://arxiv.org/abs/2402.15089
- ACIBench 幻觉标注(临床域检测器迁移差):https://arxiv.org/abs/2506.00448
- 忠实度指标 meta-eval(细粒度参照最优):https://pubmed.ncbi.nlm.nih.gov/39350919
- 自我修正无外部反馈无效(ICLR 2024):https://arxiv.org/abs/2310.01798
- Med-HEAL 自评+外部核验组合:https://arxiv.org/html/2606.01301v1
- 思考型模型幻觉效应训练依赖(Apple 2025):https://arxiv.org/abs/2505.23646
- 语义熵(Nature 2024):https://www.nature.com/articles/s41586-024-07421-0
- CAD(NAACL 2024):https://aclanthology.org/2024.naacl-short.69 ;DoLa(ICLR 2024):
  https://arxiv.org/abs/2309.03883
- Self-Para-Consistency(Findings of ACL 2024):https://aclanthology.org/2024.findings-acl.842.pdf
- k 投票医学任务经济性(PLOS Dig Health 2025):
  https://journals.plos.org/digitalhealth/article?id=10.1371/journal.pdig.0001182
- ROUGE-SEM(ESWA 2024):https://www.sciencedirect.com/science/article/abs/pii/S0957417423018663
- 中文医学幻觉评测基准(LREC-COLING 2024):https://aclanthology.org/2024.lrec-main.428
