# FunASR 实现笔记：SeACo-Paraformer（热词）+ CAM++ 说话人分离（Windows / CPU）

> 来源说明：本文件由仓库外的实现环境速查笔记原样收录（2026-10-01），供接入真实模型时随仓库查阅。
> 面向实现工程师的 API 用法速查。所有关键论断附来源 URL；无法确证的点标注 **未证实**。
> 配套选型结论见仓库 `docs/research/local-asr-llm-options.md`（本文只管"怎么用"）。

---

## 0. 模型别名 → 完整模型 ID 速查表

FunASR 的 `AutoModel` 接受短别名或完整模型 ID，别名映射定义在源码 `funasr/download/name_maps_from_hub.py`
（[源码](https://raw.githubusercontent.com/modelscope/FunASR/main/funasr/download/name_maps_from_hub.py)）：

| 别名（ModelScope hub，默认） | 完整模型 ID |
|---|---|
| `paraformer-zh` | `iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`（**就是热词版 SeACo**） |
| `paraformer` | `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`（非热词版） |
| `fsmn-vad` | `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` |
| `ct-punc` | `iic/punc_ct-transformer_cn-en-common-vocab471067-large`（中英） |
| `ct-punc-c` | `iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch`（纯中文） |
| `cam++` | `iic/speech_campplus_sv_zh-cn_16k-common` |

要点：
- **没有 `seaco-paraformer` 这个别名**。要热词版就用 `paraformer-zh` 或直接写完整 ID。
- 走 HuggingFace hub（`hub="hf"`）时 `paraformer` / `paraformer-zh` 都映射到 `funasr/paraformer-zh`。

---

## 1. 完整调用代码（VAD + 热词 ASR + 标点 + 说话人分离）

最小可用代码（Python ≥3.8）：

```python
from funasr import AutoModel

model = AutoModel(
    model="paraformer-zh",        # 别名 = iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch（热词版 SeACo）
    vad_model="fsmn-vad",
    punc_model="ct-punc",
    spk_model="cam++",
    vad_kwargs={"max_single_segment_time": 30000},  # VAD 单段最长 30s（长音频建议设，单位 ms）
    device="cpu",                 # GPU 机器改为 "cuda" / "cuda:0"
    ncpu=4,                       # CPU 线程数
    disable_update=True,          # 跳过 SDK 启动时的联网版本检查（离线部署必加）
)

res = model.generate(
    input="consult.wav",
    batch_size_s=300,             # VAD 分段按 300s 一批送 ASR
    sentence_timestamp=True,      # 要求句级时间戳/句子信息
    hotword="阿莫西林 布洛芬 心肌梗死 动态心电图 头孢克肟",
)
```

依据：
- 官方 Quickstart 给的同款流水线：`AutoModel(model="paraformer-zh", vad_model="fsmn-vad", punc_model="ct-punc", vad_kwargs={"max_single_segment_time": 30000}, device="cpu", disable_update=True, ...)`，并明确"加 spk_model=\"cam++\" 即得说话人分离"（[funasr.com/docs/quickstart.html](https://www.funasr.com/docs/quickstart.html)）
- HuggingFace 官方模型卡的组合示例：`model=funasr/paraformer-zh + vad_model=funasr/fsmn-vad + punc_model=funasr/ct-punc + spk_model=funasr/campplus`（[huggingface.co/funasr/paraformer-zh](https://huggingface.co/funasr/paraformer-zh)）
- GitHub README 亦含 `spk_model="cam++"` 的组合调用（[github.com/modelscope/FunASR](https://github.com/modelscope/FunASR)）

### 热词（hotword）参数说明

- **传法**：`model.generate(..., hotword="词1 词2 词3")`，**空格分隔的字符串**，在 generate 调用时传（不是 AutoModel 构造参数）。官方原文示例：`biased_results = model.generate(input=audio, hotword="魔搭 达摩院")`（[Quickstart](https://www.funasr.com/docs/quickstart.html)）
- 性质：模型级 context biasing（提升召回），**不保证一定出现在结果里**（官方原话 "model-level context biasing, not guaranteed word insertion"）
- **易混点（官方明确警告）**：`hotword`（SeACo，单数）/ `hotwords`（Fun-ASR-Nano，复数）/ `language` 三者**不是通用可互换的 SDK 选项**，传错模型会无效
- 另有 SDK 级事后替换（非模型热词）：
  ```python
  res = model.generate(
      input="consult.wav",
      postprocess_hotwords={"科大迅飞": "科大讯飞"},     # 错词→正词 映射，做模糊匹配替换
      return_postprocess_hotword_matches=True,
  )
  ```
  模糊匹配依赖 `pypinyin` + `rapidfuzz`（[Quickstart](https://www.funasr.com/docs/quickstart.html)）

### 约束提醒

- CAM++ 分离**只支持离线/文件转写**，不支持流式实时模式（本项目是录音后处理，不受影响）。来源：[阿里云开发者社区问答](https://developer.aliyun.com/ask/604300)

---

## 2. 输出结构（带 spk 标签的分段时间戳）

`res` 是 list；`res[0]` 是 dict。官方教程对键名的说明（[tutorial](https://github.com/modelscope/FunASR/blob/main/docs/tutorial/README.md)、[Quickstart](https://www.funasr.com/docs/quickstart.html)）：

- 顶层：`res[0]["key"]`（输入标识）、`res[0]["text"]`（整段拼接文本，带标点）、`res[0]["timestamp"]`（**字级**时间戳，`[[start_ms, end_ms], ...]`）
- 句级：`res[0]["sentence_info"]` 是 list，每个元素含 `start` / `end`（句起止 ms）、`text`（句文本）、`spk`（说话人编号，CAM++ 聚类分配的**局部编号，非真实身份**）
- 官方明确：**spk 只从 `sentence_info` 里读，不要读外层的**

社区整理的典型结构（**务必打印实测，官方教程明确说句边界依赖时间戳/标点对齐，可能回退到 VAD 分段**）：

```json
[{
  "key": "consult.wav",
  "text": "最近哪里不舒服？头疼，吃了布洛芬。",
  "timestamp": [[360, 440], [440, 560], ...],
  "sentence_info": [
    {"text": "最近哪里不舒服？", "start": 360,  "end": 1820, "timestamp": [[360,440],[440,560],...], "spk": 0},
    {"text": "头疼，吃了布洛芬。", "start": 2120, "end": 3890, "timestamp": [...],                  "spk": 1}
  ]
}]
```

遍历写法：

```python
for seg in res[0]["sentence_info"]:
    print(f"[spk{seg['spk']}] {seg['start']}-{seg['end']}ms  {seg['text']}")
```

**坑：句文本的键名因模型而异**——Paraformer 系是 `text`，SenseVoice 官方示例是 `sentence`（GitHub README SenseVoice 例：`seg['start']`、`seg['spk']、seg['sentence']`）。实现时先 `print(res)` 看一眼再取键（官方教程同样建议检查实际返回数据）。

医生/患者角色映射：`spk` 只是 0/1 编号，需按说话时长/提问句式等业务规则映射为"医生/患者"（官方原话：标签"不是经过验证的真实身份"）。

---

## 3. Windows pip 安装要点

官方顺序（[GitHub README](https://github.com/modelscope/FunASR)、[PyPI](https://pypi.org/project/funasr/)）：**先装匹配的 torch，再装 funasr**。

```bash
# 1) CPU 版 torch（Windows 下 PyPI 默认轮子即 CPU 版；本机无 N 卡就用这个）
pip install torch torchaudio

# 2) funasr（默认从 ModelScope 下载模型，建议同时装 modelscope 包）
pip install funasr modelscope

# 国内网络加镜像（任选其一）
pip install funasr modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple
```

- Python ≥3.8（PyPI metadata 写 ≥3.7，README 写 ≥3.8）
- GPU 机器改为：`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124`（CUDA 版本到 [pytorch.org](https://pytorch.org/get-started/locally/) 选对应 wheel），装完用 `torch.cuda.is_available()` 验证
- `modelscope` 是否为 funasr 的硬依赖 **未证实**（PyPI 依赖列表未展示）；但默认 `hub="ms"` 的模型下载走 ModelScope，社区惯例是两个都装
- 常见报错：`ctc-segmentation` 构建失败 "Microsoft Visual C++ 14.0 or greater is required" → 装 **Microsoft C++ Build Tools**（勾选 C++ 桌面开发 + Windows SDK）。来源：[FunASR Windows 安装 Wiki](https://github.com/modelscope/FunASR/wiki/windows%E7%8E%AF%E5%A2%83%E5%AE%89%E8%A3%85/312de86cf86328b9efae38f663be194334012e9a)
- 该 Wiki 本身较旧（Python 3.7 / conda / CUDA 11.6 时代），安装命令以 GitHub README / [funasr.com/docs/installation.html](https://www.funasr.com/docs/installation.html) 为准，Wiki 只参考报错处理
- 音频格式：非 wav 输入会走 ffmpeg 解码，**未证实**当前版本是否内置解码器，稳妥做法是入口处统一转 16k 单声道 wav（**未证实**，需实测）

---

## 4. 模型自动下载位置 与 离线预置

### 自动下载位置

- `hub` 参数默认 `"ms"`（ModelScope），可设 `"hf"` 切到 HuggingFace（[tutorial](https://github.com/modelscope/FunASR/blob/main/docs/tutorial/README.md)）
- ModelScope 默认缓存：`~/.cache/modelscope/hub`，Windows 即 `C:\Users\<用户名>\.cache\modelscope\hub`；可用环境变量 `MODELSCOPE_CACHE` 重定向到其他盘。来源：[CSDN 缓存路径修改](https://blog.csdn.net/Aislli/article/details/147126912)、[阿里云问答](https://developer.aliyun.com/ask/664287)
- 查看实际模型目录：加载后打印 `model.model_path`（官方教程提供）

### 离线预置（两步）

**第一步**：在联网机器上预下载（四个模型都要）：

```bash
pip install modelscope

modelscope download --model iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch --local_dir .\models\seaco-paraformer
modelscope download --model iic/speech_fsmn_vad_zh-cn-16k-common-pytorch                       --local_dir .\models\fsmn-vad
modelscope download --model iic/punc_ct-transformer_cn-en-common-vocab471067-large             --local_dir .\models\ct-punc
modelscope download --model iic/speech_campplus_sv_zh-cn_16k-common                            --local_dir .\models\cam-plus
```

（`--local_dir` 优先级高于 `cache_dir`；CLI 用法来源：[ModelScope 官方下载文档](https://modelscope.cn/docs/models/download)、[CSDN 下载方式汇总](https://blog.csdn.net/2509_92058858/article/details/148007357)）

**第二步**：离线机器上全部传本地目录路径（`model` 参数接受本地目录，[tutorial](https://github.com/modelscope/FunASR/blob/main/docs/tutorial/README.md)）：

```python
model = AutoModel(
    model=r".\models\seaco-paraformer",
    vad_model=r".\models\fsmn-vad",
    punc_model=r".\models\ct-punc",
    spk_model=r".\models\cam-plus",
    device="cpu",
    disable_update=True,   # 跳过启动时的联网版本检查，离线必加
)
```

注意：`disable_update=True` 只跳过版本检查；模型传本地路径后即完全无网络请求（官方离线清单要求"准备完整本地模型目录"，各目录需含 config/权重全部文件）。

---

## 5. GPU / CPU 切换

- 一个参数：`AutoModel(..., device="cpu")` 或 `device="cuda"` / `device="cuda:0"`（GitHub README 两种示例都有：[README](https://github.com/modelscope/FunASR)）
- 官方建议先 `torch.cuda.is_available()` 为 True 再用 cuda，否则用 cpu
- 本机（7800X3D，无 N 卡）：装 **CPU 版 torch + `device="cpu"`**；`ncpu=N` 控制 CPU 推理线程（Quickstart 示例 `ncpu=4`）
- 多卡时用 `cuda:0` / `cuda:1` 指定

---

## 附：来源索引

- FunASR GitHub README（安装顺序、AutoModel 示例、device 说明）：https://github.com/modelscope/FunASR
- 官方 Quickstart（paraformer-zh 流水线、hotword、sentence_info 键名、offline 清单）：https://www.funasr.com/docs/quickstart.html
- 官方 Tutorial（hub 参数、本地目录、ncpu、disable_update）：https://github.com/modelscope/FunASR/blob/main/docs/tutorial/README.md
- 别名映射源码：https://raw.githubusercontent.com/modelscope/FunASR/main/funasr/download/name_maps_from_hub.py
- HuggingFace paraformer-zh 模型卡（四件套组合示例）：https://huggingface.co/funasr/paraformer-zh
- PyPI funasr（Python 版本、安装）：https://pypi.org/project/funasr/
- Windows 安装 Wiki（MSVC 报错处理）：https://github.com/modelscope/FunASR/wiki/windows%E7%8E%AF%E5%A2%83%E5%AE%89%E8%A3%85/312de86cf86328b9efae38f663be194334012e9a
- ModelScope 下载文档：https://modelscope.cn/docs/models/download
- ModelScope 缓存目录/MODELSCOPE_CACHE：https://blog.csdn.net/Aislli/article/details/147126912 、https://developer.aliyun.com/ask/664287
- CAM++ 仅离线模式：https://developer.aliyun.com/ask/604300
- 分离效果官方推荐 Paraformer+CAM++：https://github.com/modelscope/FunASR/issues/2944
