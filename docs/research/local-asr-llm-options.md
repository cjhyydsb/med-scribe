# 本地部署调研：中文问诊 ASR + 病历抽取 LLM（CPU-only 方案）

> 调研日期：2026-10-01
> 硬件约束：AMD Ryzen 7 7800X3D（8 核 Zen4，无独立 NVIDIA GPU）+ 79GB 内存，Windows
> 场景：医生-患者问诊录音（中文、含医学术语/口音/语速快）→ 转写（区分说话人）→ 本地 LLM 按 JSON Schema 抽取病历字段 → 按模板生成门诊病历
> 说明：所有关键论断附来源 URL；无法从公开资料证实的结论明确标注 **未证实**；标注 **估算** 的数字为本报告基于公开数据的推算，需在目标机上实测。

---

## 一、本地 ASR（中文问诊对话 + 说话人分离）

### 对比总览

| 维度 | FunASR（Paraformer+CAM++） | faster-whisper / whisper.cpp | SenseVoice-Small | sherpa-onnx（组合框架） |
|---|---|---|---|---|
| 中文准确率 | 优（AISHELL-1 CER ~1-2.9%，热词可定制） | 中（中文 CER ~5%+，幻觉明显） | 优（官方称中文优于 Whisper） | 取决于所选模型（Paraformer/SenseVoice） |
| 说话人分离 | 原生集成（CAM++，离线模式） | 无，需外接 pyannote | 无，需 FunASR 组合 CAM++ | 原生集成（pyannote segmentation + 嵌入聚类） |
| CPU 实时率（RTF） | ONNX 后 ~0.02-0.04（官方） | large-v3 CPU 上 RTF≈1-3；turbo 接近实时 | 极快（官方称比 Whisper-Large 快 15 倍） | 与所选模型同级，端侧定位 |
| Windows | 支持（pip + Windows SDK） | 支持 | 支持（随 FunASR） | 支持（x64 官方二进制） |
| 代码许可证 | MIT（模型各自许可） | MIT（faster-whisper）/ MIT（whisper） | 代码 MIT，模型 FunASR Model License | Apache-2.0 |
| 15 分钟音频端到端 | **约 1-3 分钟（估算）** | **约 20-60 分钟（large-v3+pyannote，估算）** | **约 1-2 分钟（估算）** | **约 1-3 分钟（估算）** |

---

### 1. FunASR（Paraformer-large + CAM++ 说话人分离 + 标点恢复）

**中文准确率**
- Paraformer-large 是 220M 参数的非自回归中文模型，AISHELL-1 上公开测试 CER 约 1.0%-2.9%，有测试低至 0.57%（社区数据，具体数字随测试集而异）：[ModelScope 模型页](https://www.modelscope.cn/models/damo/speech_paraformer-large_asr_nat-zh-cn-16k-aishell1-vocab8404-pytorch/summary)、[腾讯云选型指南](https://cloud.tencent.com/developer/article/2642961)
- 第三方实测：Paraformer 平均字符错误率比 Whisper 低约 5.1 个百分点，在噪声、口音、多人混杂场景优势明显，其中**医疗场景（S3）差距尤为显著**：[Paraformer vs Whisper 实测对比（CSDN）](https://agent.csdn.net/6a4e618b662f9a54cb8be8bd.html)
- 社区知名评测指出 Whisper large-v3 中文幻觉严重，Paraformer 在速度、稳定性、中文质量上显著更优：[Seaco-Paraformer vs Whisper-large-v3 中文实测](https://tencentcloud.csdn.net/69eaac620a2f6a37c5a4f365.html)
- **医学术语适配**：Seaco-Paraformer（热词版）支持热词定制，可把科室常用药名/诊断词注入，提升专有名词召回：[ModelScope paraformer-large-contextual ONNX](https://modelscope.cn/models/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404-onnx)

**说话人分离（diarization）**
- 官方推荐组合即 `Paraformer-large + spk_model="cam++"`（revision v2.0.2），一行配置打通 VAD + ASR + 标点 + 说话人分离：[Paraformer 分角色识别 demo（知乎）](https://zhuanlan.zhihu.com/p/1915403159033087709)
- FunASR 官方 issue 明确回复：**对分离效果要求高时推荐继续用 Paraformer + CAM++（最成熟）**，新模型（Fun-ASR-Nano）的 SPK 功能仍在改进：[GitHub Issue #2944](https://github.com/modelscope/FunASR/issues/2944)
- 限制：CAM++ 分离目前仅支持**离线/文件转写**模式，流式实时模式不支持（本项目为录音后处理，不受影响）：[阿里云开发者社区问答](https://developer.aliyun.com/ask/604300)

**CPU 实时率**
- 官方数据：Paraformer-large 用 ONNX Runtime 部署后 CPU 推理速度提升近 3 倍，**RTF 0.110 → 0.038**：[ModelScope 模型页](https://www.modelscope.cn/models/damo/speech_paraformer-large_asr_nat-zh-cn-16k-aishell1-vocab8404-pytorch/summary)
- 社区实测 AISHELL recipe 在 CPU 上 RTF≈0.023：[阿里云开发者社区](https://developer.aliyun.com/ask/614771)
- 按 RTF 0.04-0.1（含 VAD/标点/分离开销）**估算**，15 分钟问诊音频端到端约 1-3 分钟；30 分钟约 2-6 分钟。未在本机实测（**未证实**，但量级依据充分）

**Windows 支持**
- `pip install funasr` 官方支持 Windows，官方 Wiki 有专门的环境安装页：[FunASR Windows 环境安装 Wiki](https://github.com/modelscope/FunASR/wiki/windows%E7%8E%AF%E5%A2%83%E5%AE%89%E8%A3%85/312de86cf86328b9efae38f663be194334012e9a)、[官方安装文档](https://www.funasr.com/docs/installation.html)
- FunASR Windows SDK v1.0 于 2023-12-04 发布，支持 CPU 离线文件转写（runtime 级部署，免装 Python 生态）：[HuggingFace paraformer-zh README](https://huggingface.co/funasr/paraformer-zh)
- 国内网络 pip 安装建议走镜像源（如上海交大镜像），否则易超时：[FunASR 避坑指南（CSDN）](https://blog.csdn.net/gitblog_00798/article/details/152110493)

**许可证**
- FunASR 工具包（含 runtime）为 **MIT**；模型权重各有独立许可，商用需按模型卡确认：[FunASR LICENSE](https://github.com/modelscope/FunASR/blob/main/LICENSE)、[官方 Quickstart 文档](https://www.funasr.com/en/docs/quickstart.html)

### 2. faster-whisper / whisper.cpp（large-v3 / turbo / distil）+ pyannote 分离

**中文效果**
- Whisper large-v3 中文 CER 约 5.14%，明显差于 Paraformer：[Paraformer 选型评测（CSDN）](https://blog.csdn.net/weixin_42309599/article/details/157279442)
- 中文**幻觉**（凭空补字、重复）是 large-v3 的已知问题：[Seaco-Paraformer vs Whisper-large-v3 实测](https://tencentcloud.csdn.net/69eaac620a2f6a37c5a4f365.html)。医疗文书场景对幻觉零容忍，这是重大减分项
- distil 系列主要为英文蒸馏，**中文基本不可用**（distil-large-v3 官方明确不支持中文，仅 en；**未在本次检索中逐字验证**，需以 [HuggingFace Distil-Whisper 模型卡](https://huggingface.co/distil-whisper/distil-large-v3) 为准）——中文场景不要选 distil

**CPU 速度（8 核，30 分钟音频要跑多久）**
- faster-whisper 官方：比 openai-whisper 快 4 倍，CPU 上用 int8 量化：[SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- CPU 上 large-v3 **普遍慢于实时（RTF > 1）**，30 分钟音频约需 30-90 分钟；large-v3-turbo int8 在现代 8 核 CPU 上约等于或略快于实时，30 分钟音频约 10-30 分钟：[SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[faster-whisper-large-v3-turbo int8 模型卡](https://huggingface.co/ThomasG/faster-whisper-large-v3-turbo-int8-fp16)（该 10-30 分钟区间为汇总社区报告的**估算**，**未在本机实测**）
- whisper.cpp 参考数据：在 2010 年双核 i5-460M 上 large-v3-turbo q4_0 为 0.077 倍实时（11 秒音频跑 142 秒）：[whisper.cpp Benchmark Report（Discussion #3752）](https://github.com/ggml-org/whisper.cpp/discussions/3752)。7800X3D（Zen4 + AVX-512 + DDR5）远快于此，但 large-v3 全量档在纯 CPU 下大概率仍无法显著超过实时（**估算**）
- Apple Silicon 上 whisper.cpp large-v3 RTF≈0.45 可作对照：[SpeakUp whisper.cpp benchmark](https://getspeakup.app/blog/whisper-cpp-benchmark-mac)

**pyannote 说话人分离**
- 代码与模型均 **MIT**，但模型在 HuggingFace 上**门控（gated）**：需注册 HF 账号并分别接受 `pyannote/segmentation-3.0` 与 `pyannote/speaker-diarization-3.1` 的条款、配置 HF token 后才能下载——纯离线部署前要先联网完成一次授权：[pyannote/speaker-diarization-3.1 模型卡](https://huggingface.co/pyannote/speaker-diarization-3.1)、[Fora Soft 生产部署指南](https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/pyannote-speaker-diarization-production)
- CPU 速度接近实时甚至更慢（社区测 RTF≈0.86），15 分钟音频分离本身就要 ~15 分钟，是整条链路的大瓶颈：[vexascribe pyannote 评测](https://vexascribe.com/pyannote-audio)
- 精度：AMI 基准 DER 约 12-14%：[pyannote.ai benchmark](https://www.pyannote.ai/benchmark)

**许可证**：whisper / faster-whisper / whisper.cpp / pyannote 代码均为 MIT（pyannote 模型门控见上）。

**结论**：在"中文医疗对话 + CPU-only"约束下，Whisper 系速度（30 分钟音频 0.5-1.5 小时）与中文幻觉问题双重不利，不推荐作为主方案。

### 3. SenseVoice-Small

**中文效果**
- 支持中文、粤语、英语、日语、韩语识别，附带语种识别、情感与音频事件标签（对问诊场景的咳嗽/笑声等事件标记有附加价值）：[SenseVoice GitHub 中文 README](https://github.com/FunAudioLLM/SenseVoice/blob/main/README_zh.md)
- 官方称在 AISHELL-1/2、WenetSpeech 等中文基准上优于 Whisper（具体 CER 数字在官方图表中，文本未给出；**未证实具体数值**）：[SenseVoice GitHub](https://github.com/FunAudioLLM/SenseVoice)

**说话人分离**
- **不自带**。官方明确：分离需通过 FunASR 组合 FSMN-VAD + 说话人分离模型（CAM++）实现：[SenseVoice GitHub 中文 README](https://github.com/FunAudioLLM/SenseVoice/blob/main/README_zh.md)

**CPU 速度**
- 非自回归架构，官方称推理速度比 Whisper-Small 快 5 倍、比 Whisper-Large 快 15 倍：[HuggingFace SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/main/README_zh.md)
- 针对 ARM CPU / x86 CPU 做过硬件感知优化，官方称 4 核 CPU 多线程即可实时（RTF<1）：[百度云技术解析](https://cloud.baidu.com/article/3664726)。15 分钟音频**估算** 1-2 分钟内完成

**许可证**
- 代码 **MIT**；SenseVoiceSmall 模型权重遵循 FunASR Model License（v1.1），**允许商用**（第 3 条为风险免责声明而非禁止商用条款，衍生模型可保留私有）：[SenseVoice GitHub](https://github.com/FunAudioLLM/SenseVoice)

**其他注意**
- SenseVoice-Small 输出无词级时间戳，做分离需依赖 VAD 切段对齐（**未证实**，使用前需验证；VAD+CAM++ 组合方案见腾讯云组合实践：[六款开源模型对比](https://cloud.tencent.com/developer/article/2642961)）
- 相比 Paraformer-large：更快更省，但**不支持热词定制**，医学术语召回弱于 SeACo-Paraformer（推断自两模型功能定位，**未直接对比实测**）

### 4. sherpa-onnx（一套框架搞定 ASR + 分离 + VAD + 标点）

- **能力**：sherpa-onnx（k2-fsa，Apache-2.0）单框架原生支持：ASR（含 SenseVoice、Paraformer、Whisper 的 ONNX 版）、**说话人分离**（diarization）、VAD（silero-vad）、标点恢复，另有 TTS/声纹等；Windows x64 官方支持，纯 CPU/onnxruntime 可离线运行（目标就是端侧/嵌入式，也能用满桌面 CPU）：[sherpa-onnx GitHub](https://github.com/k2-fsa/sherpa-onnx)
- **分离实现**：官方文档有 Speaker Diarization 专章，Python API 需 sherpa-onnx ≥ 1.10.28，提供 `offline-speaker-diarization.py` 官方示例；技术路线为 pyannote segmentation（PyanNet）ONNX + 3D-Speaker 说话人嵌入 + 聚类：[官方文档 Speaker Diarization](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html)、[Python API 示例](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/python.html)、[示例源码](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/offline-speaker-diarization.py)、[PyanNet 分割模型说明（CSDN）](https://blog.csdn.net/gitblog_00366/article/details/165307562)
- **CPU 速度**：定位即低资源端侧（树莓派/RISC-V 均可跑），社区称延迟毫秒级：[gitcode 文章](https://blog.gitcode.com/37899ad0aa8254bba6d800c0eb153b2e.html)。官方未给出统一 RTF benchmark（**未证实具体数值**），但运行 SenseVoice/Paraformer ONNX 时速度量级与上两节一致
- **本项目的意义**：sherpa-onnx 是"部署形态"，模型仍是阿里系（Paraformer/SenseVoice + pyannote 分割 ONNX）。相比直接用 FunASR Python 包，sherpa-onnx 更适合打包成 Windows 本地应用（免 Python 依赖树），但生态/文档以英文为主，分离效果调参（聚类阈值、说话人数）需要自己摸索
- **许可证**：Apache-2.0（[GitHub](https://github.com/k2-fsa/sherpa-onnx)）；所用模型权重遵循各自许可

### ASR 小结（针对医疗口语对话）

1. **准确率**：中文场景 Paraformer 系与 SenseVoice 明显优于 Whisper，且医疗场景有直接对比数据支持（[Paraformer vs Whisper 医疗场景实测](https://agent.csdn.net/6a4e618b662f9a54cb8be8bd.html)）；Whisper 中文幻觉对病历生成是硬伤
2. **说话人分离**：两人（医生/患者）对话是最简单的分离场景；FunASR 的 Paraformer+CAM++ 是国内最成熟、一体化程度最高的组合（[GitHub Issue #2944 官方推荐](https://github.com/modelscope/FunASR/issues/2944)）。pyannote 在 Whisper 路线里 CPU 开销大（RTF≈0.86）
3. **CPU-only 端到端耗时量级（15 分钟音频，8 核，估算）**：
   - FunASR / sherpa-onnx（Paraformer 或 SenseVoice + CAM++）：**约 1-3 分钟**
   - whisper.cpp / faster-whisper large-v3 + pyannote：**约 20-60 分钟（不可接受）**；turbo 档可压缩到 ~15-40 分钟，仍慢且中文质量打折
4. **医学术语**：SeACo-Paraformer 热词定制是唯一能注入科室词表的选项，对药名/检查名的召回有实质价值：[ModelScope 热词版模型卡](https://modelscope.cn/models/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404-onnx)

---

## 二、本地 LLM（转写文本 → 结构化病历字段抽取）

### 对比总览

| 模型 | 参数/架构 | 量化后体积 | CPU 生成速度（8 核量级） | 结构化抽取质量预期 | 许可证 |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B（本机已装） | 35.5B MoE，激活 ~3B | Q4_K_M ≈ 22-24GB | **约 5-15 tok/s（估算）** | 最好（媲美 27B 级稠密模型） | Apache-2.0 |
| Qwen3-8B | 8B 稠密 | Q4 ≈ 5GB | ~19.5 tok/s（社区实测） | 良好，复杂 schema 遵循弱于 MoE 大模型 | Apache-2.0 |
| Qwen2.5-7B-Instruct | 7B 稠密 | Q4 ≈ 4.5GB | ~10-17 tok/s（带宽推算） | 良好，无思考模式 | Apache-2.0 |
| GLM-4-9B-Chat | 9B 稠密 | INT4 ≈ 9GB | **约 5-8 tok/s（估算，未证实）** | 中文强，抽取无公开评测 | GLM-4 许可（需核对） |
| DeepSeek-R1-Distill-7B/8B | 稠密 + 长思考链 | Q4 ≈ 4.5-5GB | 数 tok/s（思考链拖累有效吞吐） | 不适合结构化抽取 | MIT |

---

### 1. Qwen3.6-35B-A3B（本机 Ollama 已装，首选验证对象）

**基本信息与能力**
- 2026 年 4 月阿里开源，35B 总参 / ~3B 激活的稀疏 MoE，原生多模态（带视觉），Apache-2.0；官方称性能媲美 Qwen3.5-27B、Gemma4-31B 等更大稠密模型：[Qwen 官方博客](https://qwen.ai/blog?id=qwen3.6-35b-a3b)、[ModelScope 模型页](https://www.modelscope.cn/models/Qwen/Qwen3.6-35B-A3B)、[知乎发布解读](https://zhuanlan.zhihu.com/p/2028227606244245698)
- Ollama 库 `qwen3.6:35b-a3b` 主量化为 Q4_K_M ≈ 22GB + 视觉投影 ~0.9GB，共 ~24GB；**79GB 内存完全放得下**：[Ollama 模型页](https://ollama.com/library/qwen3.6:35b-a3b)
- **中文医疗文本抽取能力**：Qwen 系中文基础强，但 Qwen3.6-35B-A3B 的公开评测集中在 agentic coding / 推理，**医疗字段抽取（NER/Schema 约束）无公开基准数据（未证实），必须用真实问诊转写自测**
- 长上下文：社区资料称支持超长上下文（最高 1M token，**未在官方页直接证实**）；几千字转写（约 5-10k token）远在能力范围内，瓶颈不在窗口而在 CPU 的 prompt 处理速度

**CPU 生成速度量级**
- Qwen3.6-35B-A3B 本身无公开 CPU benchmark（**未证实**）。最接近的参照是前代 Qwen3-30B-A3B（同为 ~3B 激活 MoE）的 CPU 数据：
  - 64 核 EPYC 9554 上 llama-bench 约 25 tok/s：[ahelpme 实测](https://ahelpme.com/ai/llamacpp-ai/llama-bench-the-qwen3-coder-30b-a3b-and-amd-epyc-9554-cpu)
  - 社区 CPU 配置 10-15 tok/s：[Reddit r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1kdsp4z/qwen_3_performance_quick_benchmarks_across)
  - ik_llama.cpp 优化后 ~18 tok/s 生成 / ~61 tok/s prompt 处理：[ik_llama.cpp 讨论](https://github.com/ikawrakow/ik_llama.cpp/discussions/666)
- 7800X3D 为 8 核 + DDR5 双通道，**估算**生成 5-15 tok/s、prompt 处理（吃满 8 核算力）数十 tok/s 量级。一次抽取任务（prompt 约 5-10k token + 输出 500-1500 token JSON）**估算耗时约 2-6 分钟**，关闭 thinking 模式可显著缩短
- 注意：MoE 每 token 只激活 ~3B 参数，生成速度远好于同总参稠密模型，这是它在 CPU 上可行的根本原因（[Unsloth 部署说明](https://unsloth.ai/docs/models/tutorials/qwen3-coder-how-to-run-locally) 印证 MoE 低激活带来的低资源需求）

**Ollama structured output（JSON Schema）支持**
- Ollama **v0.5 起原生支持 structured outputs**：`format` 参数直接传完整 JSON Schema（不只是 `format: "json"`），用 grammar 约束采样保证输出符合 schema（类型/枚举/必填字段）：[Ollama 官方文档](https://docs.ollama.com/capabilities/structured-outputs)、[Ollama 官方博客](https://ollama.com/blog/structured-outputs)、[技术原理分析](https://blog.danielclayton.co.uk/posts/ollama-structured-outputs)
- 原生 `/api/generate`、`/api/chat` 端点均支持；**OpenAI 兼容端点的 `response_format: json_schema` 支持不完整**（社区 issue 跟进中），建议直接走 Ollama 原生 API 或 LangChain `with_structured_output(method="json_schema")`：[GitHub Issue #10001](https://github.com/ollama/ollama/issues/10001)、[LangChain 文档](https://reference.langchain.com/python/langchain-ollama/chat_models/ChatOllama/with_structured_output)、[Instructor 集成](https://python.useinstructor.com/integrations/ollama)
- 注意：Ollama Cloud 不支持 structured outputs（本地部署不受影响）：[官方文档](https://docs.ollama.com/capabilities/structured-outputs)

### 2. 更小的替代：Qwen3-8B / Qwen2.5-7B-Instruct

- **Qwen3-8B**：CPU 实测约 **19.5 tok/s**（生成 1509 token 用时 1 分 19 秒）：[Reddit r/ollama 实测](https://www.reddit.com/r/ollama/comments/1tqsz66/benchmarked_qwen_3_8b_llama_31_8b_qwen_25_7b_vs)。Q4 量化约 5GB，prompt 处理也更快，单次抽取**估算 1-2 分钟**
- **Qwen2.5-7B-Instruct**：Q4 约 4.5GB；按内存带宽推算（DDR5 双通道 ~75GB/s ÷ 模型体积）约 10-17 tok/s（**推算值，未单独实测**）：[Reddit 对照讨论](https://www.reddit.com/r/ollama/comments/1tqsz66/benchmarked_qwen_3_8b_llama_31_8b_qwen_25_7b_vs)
- **质量权衡**：小模型在简单 schema（字段少、类型明确）下与 MoE 大模型差距不大，但在**复杂嵌套 schema、长转写中多字段一致性、医学术语归一化（如"心梗"→"急性心肌梗死"）**上会明显掉链子；Qwen3-8B 有 thinking 模式（可关），Qwen2.5 无。两者均 Apache-2.0。**未找到中文医疗抽取的公开对比评测（未证实），建议本机 A/B 实测**

### 3. GLM-4-9B / DeepSeek-R1-Distill 系

- **GLM-4-9B-Chat**：中文能力超过 Llama-3-8B（[Awesome-Chinese-LLM 汇总](https://github.com/AiHubCN/Awesome-Chinese-LLM)），有 GGUF + llama.cpp 部署路径（[CPU 推理验证教程](https://blog.csdn.net/weixin_42590539/article/details/158219519)），INT4 约 9GB（[量化对比](https://blog.csdn.net/weixin_43305138/article/details/158566460)）。但：稠密 9B 在 CPU 上生成速度**估算**仅 5-8 tok/s（**未证实，无公开 CPU benchmark**），比 Qwen3-8B 慢（参数更大）；相比 Qwen 系在 Ollama 生态的即开即用与 structured output 成熟度，无明确优势；医疗抽取无公开评测（**未证实**）
- **DeepSeek-R1-Distill（7B/8B/14B）**：R1 蒸馏版输出前会生成数百至数千 token 的思考链，在 CPU 低 tok/s 下**有效吞吐极差**（等价于每次抽取多等数分钟）；Ollama 新版本还存在 CPU 推理变慢的已知问题（[GitHub Issue #15063](https://github.com/ollama/ollama/issues/15063)、[#10814](https://github.com/ollama/ollama/issues/10814)）；推理型输出与"严格 JSON Schema 受限输出"的目标形态不匹配。**不推荐用于本任务**

### LLM 小结（结构化抽取 + 长转写）

1. **质量与速度的最佳平衡**：Qwen3.6-35B-A3B（已装）。MoE 架构让 CPU 生成速度达到小模型量级、质量达到 27B 级稠密模型；79GB 内存覆盖 24GB 模型绰绰有余，还能同时驻留 ASR 服务
2. **速度优先的降级档**：Qwen3-8B（约 19.5 tok/s），适合做交互式/草稿生成，或批量回填
3. **务必用 Ollama 的 JSON Schema structured output**（v0.5+ 原生 `format` 参数），而不是裸 prompt + 事后解析；走原生 API 而非 OpenAI 兼容端点
4. **长转写处理**：几千字（~10k token）对任何候选模型都在上下文窗口内；CPU 瓶颈在 prompt 处理速度。若后续要支持超长录音，可用"分段抽取 + 合并"策略规避（工程手段，无需更大窗口）
5. 关闭 thinking 模式跑抽取（思考链对 schema 化抽取增益有限，却线性增加 CPU 时间）

---

## 三、推荐组合及理由

### 推荐方案

**ASR：FunASR 全家桶 —— SeACo-Paraformer-large（热词版）+ FSMN-VAD + CT-Transformers 标点 + CAM++ 说话人分离**
- 开发期直接用 FunASR Python 包（Windows pip 可装）；若要免 Python 依赖打包成桌面应用，迁移到 **sherpa-onnx**（Apache-2.0，单框架覆盖 ASR/VAD/标点/分离，Windows x64 官方支持），模型仍是同一批 ONNX 权重
- 热词表注入科室常用药品/检查/诊断词，提升医学术语召回

**LLM：Qwen3.6-35B-A3B（本机 Ollama 已装）为主 + Qwen3-8B 为快速档，均通过 Ollama structured output（JSON Schema）输出**

### 推荐理由

1. **中文医疗对话准确率**：Paraformer 系在中文（尤其噪声/口音/医疗场景）上显著优于 Whisper，且有热词定制这一针对医学术语的唯一手段；Whisper large-v3 在 CPU 上慢 1-2 个数量级且中文幻觉风险对病历场景不可接受
2. **说话人分离**：医生-患者两人对话是最简单的分离场景；FunASR 的 CAM++ 与 ASR 一体化（官方推荐组合），省去 pyannote 的 HF 门控授权与接近实时的 CPU 开销
3. **端到端耗时可控**：15 分钟问诊音频，ASR 约 1-3 分钟（估算）+ LLM 抽取约 2-6 分钟（估算），单份病历 5-10 分钟内产出，可满足门诊后批量处理的节奏；Whisper 系方案仅 ASR 一项就要 20-60 分钟
4. **CPU 上的 LLM 可行性**：MoE ~3B 激活参数是 CPU-only 跑大模型的唯一现实路径，质量对齐 27B 级稠密模型；Qwen3-8B 作为对照/快速档，用真实数据 A/B 后定稿
5. **合规与离线**：全链路 Apache-2.0/MIT（模型权重按模型卡：FunASR 系模型许可允许商用），无 HF 门控依赖（避开 pyannote），可完全离线安装运行

### 上线前必须自测的清单（本次调研无法用公开数据回答的部分）

- [ ] Qwen3.6-35B-A3B 在真实问诊转写上的抽取准确率（公开评测只覆盖 coding；**未证实**）
- [ ] 本机 8 核实测：ASR RTF、LLM tok/s 与单份病历端到端耗时（本文所有耗时均为估算）
- [ ] CAM++ 在目标科室真实录音上的分离准确率（两人场景预期良好，但语速快/抢话时需调聚类参数）
- [ ] SenseVoice-Small vs SeACo-Paraformer：速度 vs 热词术语召回的取舍（若 SenseVoice 足够好可进一步提速）
- [ ] GLM-4-9B 作为备选的 CPU 速度与抽取质量（无公开数据，**未证实**）

---

## 附：主要来源索引

**ASR**
- FunASR GitHub（MIT、模型许可分离）：https://github.com/modelscope/FunASR
- Paraformer-large AISHELL 版模型页（ONNX RTF 0.110→0.038）：https://www.modelscope.cn/models/damo/speech_paraformer-large_asr_nat-zh-cn-16k-aishell1-vocab8404-pytorch/summary
- 官方推荐 Paraformer+CAM++ 做分离：https://github.com/modelscope/FunASR/issues/2944
- Paraformer vs Whisper 中文/医疗场景实测：https://agent.csdn.net/6a4e618b662f9a54cb8be8bd.html
- 分角色识别 demo：https://zhuanlan.zhihu.com/p/1915403159033087709
- 热词版模型卡：https://modelscope.cn/models/iic/speech_paraformer-large-contextual_asr_nat-zh-cn-16k-common-vocab8404-onnx
- FunASR Windows 安装 Wiki：https://github.com/modelscope/FunASR/wiki/windows%E7%8E%AF%E5%A2%83%E5%AE%89%E8%A3%85/312de86cf86328b9efae38f663be194334012e9a
- faster-whisper：https://github.com/SYSTRAN/faster-whisper
- whisper.cpp CPU benchmark：https://github.com/ggml-org/whisper.cpp/discussions/3752
- pyannote speaker-diarization-3.1（MIT、门控）：https://huggingface.co/pyannote/speaker-diarization-3.1
- pyannote CPU 速度评测：https://vexascribe.com/pyannote-audio
- SenseVoice GitHub（中文 README、许可说明）：https://github.com/FunAudioLLM/SenseVoice
- SenseVoice 速度声明（HF 模型卡）：https://huggingface.co/FunAudioLLM/SenseVoiceSmall/blob/main/README_zh.md
- sherpa-onnx GitHub（Apache-2.0、功能清单）：https://github.com/k2-fsa/sherpa-onnx
- sherpa-onnx 说话人分离文档：https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/index.html

**LLM**
- Qwen3.6-35B-A3B 官方博客：https://qwen.ai/blog?id=qwen3.6-35b-a3b
- Qwen3.6-35B-A3B ModelScope：https://www.modelscope.cn/models/Qwen/Qwen3.6-35B-A3B
- Ollama qwen3.6:35b-a3b：https://ollama.com/library/qwen3.6:35b-a3b
- Qwen3-30B-A3B CPU llama-bench（EPYC）：https://ahelpme.com/ai/llamacpp-ai/llama-bench-the-qwen3-coder-30b-a3b-and-amd-epyc-9554-cpu
- Qwen3 CPU 社区实测：https://www.reddit.com/r/LocalLLaMA/comments/1kdsp4z/qwen_3_performance_quick_benchmarks_across
- ik_llama.cpp CPU 讨论：https://github.com/ikawrakow/ik_llama.cpp/discussions/666
- Qwen3-8B CPU 实测：https://www.reddit.com/r/ollama/comments/1tqsz66/benchmarked_qwen_3_8b_llama_31_8b_qwen_25_7b_vs
- Ollama structured outputs 官方文档：https://docs.ollama.com/capabilities/structured-outputs
- Ollama structured outputs 博客：https://ollama.com/blog/structured-outputs
- Ollama OpenAI 兼容 json_schema issue：https://github.com/ollama/ollama/issues/10001
- GLM-4-9B GGUF/CPU 教程：https://blog.csdn.net/weixin_42590539/article/details/158219519
- Awesome-Chinese-LLM：https://github.com/AiHubCN/Awesome-Chinese-LLM
- Ollama DeepSeek R1 CPU 性能 issue：https://github.com/ollama/ollama/issues/15063
