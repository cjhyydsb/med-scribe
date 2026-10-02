# 中文医疗问诊 benchmark 选型调研

> 调研日期:2026-10-02。目的:为 LLM 病历抽取验证挑选 10~20 段医患问诊对话作端到端测试输入。
> 调研方式:WebSearch + 直接下载样本验证(GitHub API / raw 文件 / HuggingFace API);IMCS-21 结论基于实际下载 `dev.json`(14.7MB, 833 条)并解析字段结构。
> 结论预告:首选 IMCS-21(唯一「带说话人标签的多轮医患对话 + 结构化病历 gold + 免申请下载 + 现成对话级划分」四项全满足)。

## 对比表

| 数据集 | 形态(可否作转写输入) | gold 病历标注 | 规模 / 语言 / 格式 | 下载 | 许可证 | 子集入私有仓库 | 对话级划分 |
|---|---|---|---|---|---|---|---|
| **IMCS-21** ★ | 多轮医患问诊,句级 `speaker: 医生/患者`(已验证) | **有**:`report` 字段 = 主诉/现病史/辅助检查/既往史/诊断/建议 6 字段,每条对话 2 份报告;另有 diagnosis、self_report(≈主诉来源)、explicit/implicit 症状标注 | 4,116 段(2472/833/811),10 种儿科疾病,平均 40 轮/580 字;中文;JSON | [github.com/lemuria-wchen/imcs21](https://github.com/lemuria-wchen/imcs21) `dataset/` 目录直接 clone,无需申请 | 仓库**无 LICENSE 文件**(GitHub API `license: null`),README 仅要求引用论文 | 无明确再分发条款;下载脚本按需采样优于提交原始数据 | 有:train/dev/test 现成 |
| **IMCS-V2 / CBLUE 3.0** ★ | 多轮医患问诊(呼吸科,成人),呼吸科扩展版 | **有**:MRG 任务 gold 为同样 6 章节(主诉/现病史/辅助检查/既往史/诊断/建议,PromptCBLUE README 明确) | 中文;JSON;规模未在公开页确认 | [天池 CBLUE 3.0 数据集页](https://tianchi.aliyun.com/dataset/177390),需阿里云登录;HF 仅见 NER 子任务镜像 [Aunderline/IMCS-V2-NER](https://huggingface.co/datasets/Aunderline/IMCS-V2-NER)(MIT),全量 MRG 无免登录镜像(未证实) | 随 CBLUE(天池报名条款) | 同上,走天池协议 | 有(接入 CBLUE 榜单的任务划分) |
| **MedDialog-CN** | 多轮对话,原始版有 `speaker: 病人/医生` utterances(已从 HF loader 脚本验证) | 无:仅医生回复文本 | 110 万对话/400 万话语,好大夫在线 2010–2020;中文;HF 加载脚本/天池 | [HF UCSD26/medical_dialog](https://huggingface.co/datasets/UCSD26/medical_dialog)、[天池 92110](https://tianchi.aliyun.com/dataset/92110) | **unknown**,版权归 haodf.com | 不建议提交原始样本(许可未定 + 平台版权) | 对话级,量大 |
| **MedDG** | 多轮义诊对话(12 种胃肠疾病,平安互联网医院) | 无结构化病历;有实体(symptom/drug 等)+ 主题标注 | 17,000+ 段,平均 ~21.6 轮;中文 | [github.com/lwgkzl/MedDG](https://github.com/lwgkzl/MedDG),数据经 [Google Drive](https://drive.google.com/drive/folders/109WnXlNhmqttxYwb4EEscYGcA_-eq8Eg)(已验证 readme.txt) | 仓库 GPL-3.0 | 内部测试可,注意 GPL 传染(不分发则无碍) | 有 train/dev/test |
| **CMD (Toyhom Chinese-medical-dialogue-data)** | **单轮问答**(department/title/question/answer CSV,已验证)不适用 | 无 | 79.2 万 QA 对,6 科室;CSV | [github.com/Toyhom/Chinese-medical-dialogue-data](https://github.com/Toyhom/Chinese-medical-dialogue-data) | MIT | 允许 | 无需(单轮) |
| **cMedQA v1/v2** | 单轮社区问答 | 无 | v2 约 10.8 万问 + 20.3 万答 | [github.com/zhangsheng93/cMedQA](https://github.com/zhangsheng93/cMedQA) / [cMedQA2](https://github.com/zhangsheng93/cMedQA2) | 明示「仅限非商业研究」 | 可,注明非商业 | 无 |
| **Huatuo-26M** | 单轮 QA | 无 | 2600 万对 | [github.com/freedomintelligence/huatuo-26m](https://github.com/freedomintelligence/huatuo-26m) | Apache-2.0(README 明示) | 允许 | 无 |
| **ChatMed (Consult)** | 在线问诊记录 + **ChatGPT 回复**(非医生回复;单轮为主) | 无病历 | 50 万条 | [HF michaelwzhu/ChatMed_Consult_Dataset](https://huggingface.co/datasets/michaelwzhu/ChatMed_Consult_Dataset) | CC-BY-4.0 | 允许(署名) | — |
| **DISC-Med-SFT** | 多轮对话 SFT(已抽头部验证,user/assistant 格式) | 部分:据项目说明含 IMCS21 改编的报告生成子集(在 2MB 头部样本中未检出,内部构成**未完全验证**) | 47 万条 | [HF Flmc/DISC-Med-SFT](https://huggingface.co/datasets/Flmc/DISC-Med-SFT) | Apache-2.0(HF 标签) | 允许 | jsonl 逐条 |
| **MZ 数据集** | 义诊多轮对话 | 仅症状/诊断标签,无病历 | 学术论文用 | 无公开下载渠道(需向作者邮件申请)——**未证实** | — | — | — |

## 结论

**首选:IMCS-21**。与本项目 8 字段的映射(实际样本验证):

- 直接映射 6/8:主诉✓ 现病史✓ 既往史✓ 辅助检查✓ 诊断✓ 处理意见≈「建议」✓
- 过敏史:无独立字段,常并入「既往史」(如样本值为「否认过敏史」)→ 按「从既往史拆分」设计评分规则
- 查体:在线儿科问诊基本无查体,gold 基本缺省 → 此字段在该数据上不可评(反向可用作 ADR-0004「未提及输出 null」的天然测试)

实操:从 `dev.json`(833 条)分层抽 10~20 条(覆盖 10 种儿科疾病);输入侧用 `dialogue`(`speaker`+`sentence` 拼成转写),gold 侧用 `report`(每条 2 份报告,取第 1 份为 gold、第 2 份做评分容差参考)。注意:① 仓库无 LICENSE 文件,引用论文 [Bioinformatics 2022, doi:10.1093/bioinformatics/btac817](https://academic.oup.com/bioinformatics/article/39/1/btac817/6947983);② 全部为儿科,科室分布窄。

**次选(补成人科室):IMCS-V2(CBLUE 3.0)**。同为「对话→结构化病历」,呼吸科成人对话可弥补儿科单一;代价是天池登录/报名下载。

其余(CMD/cMedQA/Huatuo-26M/ChatMed)均为单轮问答,与「对话转写→8 字段病历」场景不匹配;MedDialog-CN 许可 unknown 且无病历 gold。
