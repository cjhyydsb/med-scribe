"""动态 few-shot 载具（票 #28 / spec #26 T-B）：train 样例库 + TF-IDF 检索 + 臂位注入。

模块做三件事：

1. **样例库构建器**：IMCS-21 train 划分（2472 条）→ 金标六字段映射到 8 字段
   初稿 schema（app.extraction.DRAFT_FIELD_KEYS）+ 归一化重叠启发式锚点——
   锚点 = 字段归一化文本与分段的共享字符二元组定位（先 ≥2 后 ≥1 两档，
   按共享度取前 MAX_ANCHORS_PER_FIELD 个分段；零重叠字段无从锚定，降 null 并
   计入构建统计）。每个样例的 draft 过契约出口校验（validate_draft_payload），
   锚点编号全部来自该样例真实分段（1..N）。
2. **检索器**：字符二元组 TF-IDF 余弦（零新依赖；原型已验证 top-3 同病种）。
   排序确定：分数降序、并列按样例 ID 升序；idf = log((1+N)/(1+df)) + 1，
   向量 L2 归一，点积只对共享二元组求和（按键排序，浮点求和顺序确定）。
3. **few-shot 臂**：FewShotTransport 包装传输层——在 baseline 请求的 system 与
   user 之间插入 k 个（样例 user，样例 assistant）消息对；model/format/options
   与两条既有消息逐字节不动（单维变换，先例 evals.think_ab.ArmTransport）。
   样例消息自带「分段编号仅在该示例内有效」说明，抑制样例锚点编号被抄进
   本次输出（不实锚点由 OllamaExtractor 剔除并计数）。
   当前样本上下文（接线点）由 FewShotExtractor.extract 设置：产品服务在后台
   线程调 extract(segments)，装饰器先把分段交给传输层做检索，跑批 harness 的
   run_sample 在终态后读 transport.snapshot() 落盘样例来源。

prompt 长度安全性：抽取 system prompt ~8.8K 字符，加样例后总长 ~11–16K，
远高于服务端崩溃谷上限（~4200 字符，见 score_semantic.JUDGE_PROMPT_CHAR_FLOOR
注释），无需填充。

数据边界（ADR-0009）：样例库是 IMCS-21 衍生数据，只落 gitignored 的
backend/evals/data/fewshot/（运行时加载），不进仓库、不进 prompt 常量；
run 产物只记样例 ID 与统计量。

用法（backend/ 目录；真实跑批先起 SSH 隧道 evals.tunnel）：

    .venv/bin/python -m evals.fewshot build            # 构建（默认读 train.json）
    .venv/bin/python -m evals.fewshot retrieve --script data/scripts/imcs21-dev-0001.json
    .venv/bin/python -m evals.run --impl ollama --model qwen3.6:35b-a3b \\
        --run-id fewshot-v1-20 --fewshot --fewshot-k 3   # few-shot 臂（对照=不加 --fewshot）
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from app.contracts import validate_draft_payload
from app.extraction import DRAFT_FIELD_KEYS, TranscriptSegmentWithId
from app.extractor_factory import DEFAULT_BASE_URL
from evals.gold import (
    ALLERGY_AFFIRMED,
    ALLERGY_DENIED,
    ALLERGY_EMPTY_PAST,
    ALLERGY_NO_MENTION,
    GOLD_KEY_TO_FIELD,
    allergy_reference,
    gold_is_empty,
    normalize_text,
)
from evals.output import dump_json

#: 样例 ID 前缀（与 evals.sample 的 imcs21-dev 前缀口径对应）。
EXAMPLE_ID_PREFIX = "imcs21-train"

#: 样例库格式版本（结构变更必须递增，load 时校验）。
LIBRARY_VERSION = 1

#: 检索条数默认值（spec 定稿：top-3）。
DEFAULT_K = 3

#: 锚点启发式：字段与分段的共享二元组数门槛（先 2 后 1 两档，零重叠即无锚点）。
MIN_SHARED_BIGRAMS = 2

#: 单字段锚点数上限（按共享度取 top 后按分段顺序输出，防长字段锚点爆炸）。
MAX_ANCHORS_PER_FIELD = 6

_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_TRAIN_JSON = _DATA_DIR / "imcs21" / "dataset" / "train.json"
DEFAULT_LIBRARY_PATH = _DATA_DIR / "fewshot" / "fewshot-library.json"

#: chat 可调用类型（与 app.ollama_extractor 同型）。
ChatCallable = Callable[..., Any]


# ---- 样例数据形态 ----


@dataclass(frozen=True)
class FewShotExample:
    """一条 few-shot 样例：分段（渲染样例 user 消息）+ 金标映射的 8 字段初稿。"""

    example_id: str
    source_id: str
    disease: str
    segments: tuple[dict, ...]  # {speaker, text}，顺序即分段编号 1..N
    draft: dict  # 8 字段载荷（键序 DRAFT_FIELD_KEYS），值 null|{text, anchor_segment_ids}


def char_bigrams(text: str) -> list[str]:
    """字符二元组（归一化文本上取相邻两字符；单字符文本无二元组）。"""
    return [text[i : i + 2] for i in range(len(text) - 1)]


# ---- 构建器：金标映射 + 归一化重叠启发式锚点 ----


def _anchor_segment_ids(field_norm: str, segment_norms: list[str]) -> list[int]:
    """锚点定位：字段归一化文本与各分段的共享二元组数（先严后宽两档）。

    每档按（共享度降序，分段号升序）取前 MAX_ANCHORS_PER_FIELD 个，输出按
    分段号升序（贴近阅读顺序）。零重叠返回空列表（上层降 null 并计数）。
    """
    field_grams = set(char_bigrams(field_norm))
    if not field_grams:
        return []
    for threshold in (MIN_SHARED_BIGRAMS, 1):
        scored: list[tuple[int, int]] = []
        for index, seg_norm in enumerate(segment_norms, start=1):
            shared = len(field_grams & set(char_bigrams(seg_norm)))
            if shared >= threshold:
                scored.append((shared, index))
        if scored:
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            chosen = scored[:MAX_ANCHORS_PER_FIELD]
            return sorted(index for _shared, index in chosen)
    return []


def _gold_field_value(gold_text: object, segment_norms: list[str]) -> dict | None:
    """金标字段文本 → 样例字段值；空表述→null，零重叠→null（无从锚定）。

    空金标口径经金标内核 gold_is_empty 判定（与评分两口径同源）。
    """
    text = str(gold_text).strip() if isinstance(gold_text, str) else ""
    if gold_is_empty(text):
        return None
    anchors = _anchor_segment_ids(normalize_text(text), segment_norms)
    if not anchors:
        return None
    return {"text": text, "anchor_segment_ids": anchors}


def _allergy_field_value(past_history_text: object, segment_norms: list[str]) -> tuple[dict | None, str]:
    """既往史 → 过敏史样例值（经金标内核 allergy_reference 四态拆分，与评分同源）。"""
    past = str(past_history_text).strip() if isinstance(past_history_text, str) else ""
    reference = allergy_reference(past)
    state = reference["state"]
    if state == ALLERGY_EMPTY_PAST:
        return None, "既往史空"
    if state == ALLERGY_NO_MENTION:
        return None, "无过敏表述"
    if state == ALLERGY_DENIED:
        return None, "否认过敏"
    allergens = reference["allergens"]  # ALLERGY_AFFIRMED：肯定过敏
    if not allergens:
        return None, "肯定过敏但未提取到过敏原"
    value = _gold_field_value("对" + "、".join(allergens) + "过敏", segment_norms)
    return value, "肯定过敏"


def build_example(record: dict, example_id: str) -> tuple[FewShotExample, dict]:
    """单条 train 记录 → (样例, 构建统计)。

    映射规则：主诉/现病史/既往史/辅助检查/诊断/建议 逐字映射对应初稿字段；
    查体恒 null（IMCS-21 gold 无此字段，ADR-0004 未提及即 null）；过敏史由
    既往史拆分（否认/未提及→null；肯定→「对<过敏原>过敏」）。
    出口校验：draft 必须过契约（validate_draft_payload），违规即抛错终止构建。
    """
    dialogue = record.get("dialogue") or []
    reports = record.get("report") or []
    if not reports:
        raise ValueError(f"源数据 {record.get('source_id', '?')} 缺少 report，无法构建样例")
    segments = tuple(
        {"speaker": utt["speaker"], "text": utt["sentence"]} for utt in dialogue
    )
    segment_norms = [normalize_text(seg["text"]) for seg in segments]
    report = reports[0]

    draft: dict = {key: None for key in DRAFT_FIELD_KEYS}  # 键序 = 表单顺序
    unanchored: list[str] = []
    for gold_key, field_key in GOLD_KEY_TO_FIELD.items():
        gold_text = report.get(gold_key)
        value = _gold_field_value(gold_text, segment_norms)
        draft[field_key] = value
        if value is None and isinstance(gold_text, str) and not gold_is_empty(gold_text):
            unanchored.append(field_key)  # 金标非空但转写零重叠：无从锚定，降 null

    draft["physical_examination"] = None  # gold 无查体字段
    allergy_value, allergy_rule = _allergy_field_value(report.get("既往史"), segment_norms)
    draft["allergy_history"] = allergy_value

    validate_draft_payload(draft)  # 出口校验：样例 assistant 回复必须过契约
    example = FewShotExample(
        example_id=example_id,
        source_id=str(record.get("source_id", "")),
        disease=record["diagnosis"],
        segments=segments,
        draft=draft,
    )
    stats = {
        "allergy_rule": allergy_rule,
        "unanchored_field_keys": unanchored,
        "nonempty_field_keys": [key for key, value in draft.items() if value is not None],
    }
    return example, stats


def build_library_payload(records: dict[str, dict], *, train_json: Path) -> dict:
    """train 记录映射 → 样例库载荷（确定性：按 source_id 升序编号，无时间戳）。

    载荷含构建规则说明（rules，与代码同源）与汇总统计（stats）；examples 为
    全部样例的分段与 draft——是 IMCS-21 衍生数据，只落 gitignored 目录。
    """
    examples: list[FewShotExample] = []
    allergy_rules: Counter[str] = Counter()
    unanchored_counts: Counter[str] = Counter()
    nonempty_counts: Counter[str] = Counter()
    per_disease: Counter[str] = Counter()
    for position, source_id in enumerate(sorted(records), start=1):
        record = dict(records[source_id])
        record.setdefault("source_id", source_id)
        example, stats = build_example(record, f"{EXAMPLE_ID_PREFIX}-{position:04d}")
        examples.append(example)
        per_disease[example.disease] += 1
        allergy_rules[stats["allergy_rule"]] += 1
        unanchored_counts.update(stats["unanchored_field_keys"])
        nonempty_counts.update(stats["nonempty_field_keys"])
    return {
        "version": LIBRARY_VERSION,
        "built_by": "evals.fewshot",
        "source_train_json": str(train_json),
        "example_count": len(examples),
        "rules": {
            "mapping": (
                "金标六字段（主诉/现病史/既往史/辅助检查/诊断/建议）逐字映射对应初稿"
                "字段；查体恒 null（IMCS-21 gold 无此字段）；过敏史由既往史拆分"
                "（否认/未提及→null，肯定→「对<过敏原>过敏」，口径同 evals.score.analyze_allergy）"
            ),
            "anchors": (
                f"归一化（全半角/中文数字/去标点，同 evals.score.normalize_text）字符二元组"
                f"重叠定位：共享二元组 ≥{MIN_SHARED_BIGRAMS}（降档 ≥1），按共享度取前 "
                f"{MAX_ANCHORS_PER_FIELD} 个分段；零重叠字段降 null（计入 unanchored 统计）"
            ),
            "retrieval": (
                "查询与样例均取转写分段文本连接的归一化字符二元组 TF-IDF"
                "（idf=log((1+N)/(1+df))+1，向量 L2 归一），余弦相似度，"
                "并列按样例 ID 升序"
            ),
            "exit_check": "每个样例 draft 过 app.contracts.validate_draft_payload 出口校验",
        },
        "stats": {
            "total": len(examples),
            "per_disease": dict(sorted(per_disease.items())),
            "nonempty_field_counts": {
                key: nonempty_counts.get(key, 0) for key in DRAFT_FIELD_KEYS
            },
            "unanchored_field_counts": {
                key: unanchored_counts.get(key, 0) for key in DRAFT_FIELD_KEYS
            },
            "allergy_rules": dict(sorted(allergy_rules.items())),
        },
        "examples": [
            {
                "example_id": ex.example_id,
                "source_id": ex.source_id,
                "disease": ex.disease,
                "segments": [dict(seg) for seg in ex.segments],
                "draft": {key: ex.draft[key] for key in DRAFT_FIELD_KEYS},
            }
            for ex in examples
        ],
    }


def save_library(payload: dict, path: Path) -> None:
    """样例库落盘（确定性序列化；路径应在 gitignored 数据目录内，ADR-0009）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(path, payload)


class ExampleLibrary:
    """运行时样例库：加载后的样例集合 + 检索器工厂。"""

    def __init__(self, examples: list[FewShotExample], meta: dict) -> None:
        self.examples = examples
        self.meta = meta
        self.by_id = {ex.example_id: ex for ex in examples}

    @property
    def example_count(self) -> int:
        return len(self.examples)

    def build_retriever(self) -> "BigramTfidfRetriever":
        return BigramTfidfRetriever(self.examples)


def load_example_library(path: Path) -> ExampleLibrary:
    """从 gitignored 数据目录加载样例库；缺失/版本不符给可行动的中文提示。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"样例库不存在：{path}。请先在 backend/ 下运行 "
            "`.venv/bin/python -m evals.fewshot build` 生成（默认读 train.json）"
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != LIBRARY_VERSION:
        raise ValueError(
            f"样例库版本不兼容：{path}（期望 v{LIBRARY_VERSION}）。请重新运行 "
            "`.venv/bin/python -m evals.fewshot build`"
        )
    examples = [
        FewShotExample(
            example_id=item["example_id"],
            source_id=item["source_id"],
            disease=item["disease"],
            segments=tuple(dict(seg) for seg in item["segments"]),
            draft={key: item["draft"][key] for key in DRAFT_FIELD_KEYS},
        )
        for item in payload["examples"]
    ]
    meta = {key: payload.get(key) for key in ("version", "source_train_json", "example_count", "rules", "stats")}
    return ExampleLibrary(examples, meta)


# ---- 检索器：字符二元组 TF-IDF 余弦 ----


def _example_query_text(example: FewShotExample) -> str:
    """检索文本 = 样例转写分段文本连接（与查询侧口径一致，不含说话人）。"""
    return "\n".join(seg["text"] for seg in example.segments)


class BigramTfidfRetriever:
    """字符二元组 TF-IDF 余弦检索器（零新依赖，排序确定）。

    文档/查询向量 = 二元组词频 × idf 后 L2 归一；idf = log((1+N)/(1+df)) + 1
    （平滑，避免 df=N 时零权重）；查询中的库外二元组权重为 0（点积无贡献）。
    分数并列按样例 ID 升序，保证同输入恒同输出。
    """

    def __init__(self, examples: list[FewShotExample]) -> None:
        self._example_ids = [ex.example_id for ex in examples]
        doc_counts = [
            Counter(char_bigrams(normalize_text(_example_query_text(ex)))) for ex in examples
        ]
        total = len(doc_counts)
        document_frequency: Counter[str] = Counter()
        for counts in doc_counts:
            document_frequency.update(counts.keys())
        self._idf = {
            gram: math.log((1 + total) / (1 + df)) + 1.0
            for gram, df in document_frequency.items()
        }
        self._vectors = [self._vectorize(counts) for counts in doc_counts]

    def _vectorize(self, counts: Counter[str]) -> dict[str, float]:
        # 库外二元组无 idf（权重 0，对点积无贡献），直接不进向量
        vector = {gram: count * self._idf[gram] for gram, count in counts.items()
                  if gram in self._idf}
        norm = math.sqrt(sum(weight * weight for weight in vector.values()))
        if norm == 0:
            return {}
        return {gram: weight / norm for gram, weight in vector.items()}

    def retrieve(self, query_text: str, k: int = DEFAULT_K) -> list[tuple[str, float]]:
        """查询文本 → 前 k 个 (样例 ID, 余弦分数)，降序；空库或空查询返回空。"""
        query_vector = self._vectorize(Counter(char_bigrams(normalize_text(query_text))))
        if not query_vector or not self._vectors:
            return []
        scored: list[tuple[float, str]] = []
        for example_id, doc_vector in zip(self._example_ids, self._vectors):
            if not doc_vector:
                scored.append((0.0, example_id))
                continue
            # 键排序后求和：浮点累加顺序确定，排序结果可复现
            shared = sorted(set(query_vector) & set(doc_vector))
            scored.append((sum(query_vector[gram] * doc_vector[gram] for gram in shared), example_id))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [(example_id, round(score, 6)) for score, example_id in scored[: max(k, 0)]]


# ---- few-shot 臂：包装传输层 + Extractor 装饰器 ----


def _example_user_message(example: FewShotExample, rank: int, total: int) -> str:
    """样例 user 消息：与真实 user 消息同构（同一指令行 + 带编号分段行）。"""
    lines = [
        f"[{index}] {seg['speaker']}: {seg['text']}"
        for index, seg in enumerate(example.segments, start=1)
    ]
    return (
        f"【示例 {rank}/{total}（其分段编号仅在本示例内有效，与后续输入无关）】\n"
        "请从以下带编号的问诊转写分段中抽取病历初稿：\n" + "\n".join(lines)
    )


def _example_assistant_message(example: FewShotExample) -> str:
    """样例 assistant 消息：金标映射的 8 字段初稿 JSON（键序 = 表单顺序）。"""
    return json.dumps(example.draft, ensure_ascii=False)


class FewShotTransport:
    """few-shot 臂位包装传输层：system 与 user 之间插入 k 个样例消息对。

    与 baseline 的唯一差异维度 = 注入的样例消息（先例 think_ab.ArmTransport）；
    model/format/options 与两条既有消息逐字节不动。当前样本分段由
    FewShotExtractor.extract 设置（set_context）；未设上下文时逐字透传且
    snapshot 为 None（不注入、不炸，可审计）。snapshot 只含样例 ID 与统计量，
    供 run.py 落盘「样例来源」（ADR-0009：不复制样例原文进产物）。
    """

    def __init__(
        self,
        *,
        retriever: BigramTfidfRetriever,
        library: ExampleLibrary,
        k: int = DEFAULT_K,
        base_url: str = DEFAULT_BASE_URL,
        inner: ChatCallable | None = None,
    ) -> None:
        self.retriever = retriever
        self.library = library
        self.k = k
        self.base_url = base_url
        self.inner = inner
        self.call_count = 0
        self.last_selection: dict | None = None
        self._context: list[TranscriptSegmentWithId] | None = None

    def set_context(self, segments: list[TranscriptSegmentWithId]) -> None:
        """记录当前样本的分段（检索查询的来源）。"""
        self._context = list(segments)

    def reset(self) -> None:
        """逐样本边界：清上下文与上次选择（run_sample 在上传前调用）。"""
        self._context = None
        self.last_selection = None

    def snapshot(self) -> dict | None:
        """最近一次调用的样例来源（只含样例 ID 与统计量）；未注入过返回 None。"""
        return dict(self.last_selection) if self.last_selection is not None else None

    def describe(self) -> dict:
        """臂位描述（落 run.json manifest，可溯源到样例库与检索配置）。"""
        return {
            "arm": "fewshot",
            "k": self.k,
            "library_version": self.library.meta.get("version"),
            "example_count": self.library.example_count,
            "source_train_json": self.library.meta.get("source_train_json"),
        }

    def _ensure_inner(self) -> ChatCallable:
        if self.inner is None:
            from ollama import Client

            self.inner = Client(host=self.base_url).chat  # 与 baseline 默认传输同款
        return self.inner

    def __call__(self, **kwargs: Any) -> Any:
        sent = dict(kwargs)
        self.call_count += 1
        if self._context is None:
            self.last_selection = None
            return self._ensure_inner()(**sent)

        query = "\n".join(seg.text for seg in self._context)
        hits = self.retriever.retrieve(query, self.k)
        examples = [self.library.by_id[example_id] for example_id, _score in hits]
        turns: list[dict[str, str]] = []
        for rank, example in enumerate(examples, start=1):
            turns.append({"role": "user", "content": _example_user_message(example, rank, len(examples))})
            turns.append({"role": "assistant", "content": _example_assistant_message(example)})
        messages = list(sent["messages"])
        sent["messages"] = [messages[0], *turns, messages[1]]

        self.last_selection = {
            "example_ids": [ex.example_id for ex in examples],
            "diseases": [ex.disease for ex in examples],
            "scores": [score for _eid, score in hits],
            "k": self.k,
            "query_segment_count": len(self._context),
            "injected": True,
        }
        return self._ensure_inner()(**sent)


class FewShotExtractor:
    """Extractor 装饰器：把当前分段设为检索上下文后委托内层（先例 TimingExtractor）。

    未定义的属性转发内层实现（OllamaExtractor 的锚点剔除计数器由此读取）。
    """

    def __init__(self, inner: Any, transport: FewShotTransport) -> None:
        self.inner = inner
        self.transport = transport

    def extract(self, segments: list[TranscriptSegmentWithId]):
        self.transport.set_context(segments)
        return self.inner.extract(segments)

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


def build_arm_extractor(
    *,
    model: str,
    base_url: str,
    library: ExampleLibrary,
    k: int = DEFAULT_K,
    inner: ChatCallable | None = None,
) -> tuple[Any, FewShotTransport]:
    """装配 few-shot 臂抽取链：OllamaExtractor + 臂位传输 + 上下文装饰器。

    返回 (extractor, transport)；transport 是 run 产物的样例来源监视器
    （snapshot/describe/reset），由跑批 harness 持有并落盘。
    """
    from app.ollama_extractor import OllamaExtractor

    transport = FewShotTransport(
        retriever=library.build_retriever(), library=library, k=k,
        base_url=base_url, inner=inner,
    )
    extractor = FewShotExtractor(
        OllamaExtractor(model=model, base_url=base_url, transport=transport), transport
    )
    return extractor, transport


# ---- 命令行 ----


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="evals.fewshot",
        description="动态 few-shot：train 样例库构建 + TF-IDF 检索冒烟（#28；跑臂用 evals.run --fewshot）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build_parser = sub.add_parser("build", help="从 train 划分构建样例库（gitignored 数据目录）")
    build_parser.add_argument("--train-json", type=Path, default=DEFAULT_TRAIN_JSON,
                              help=f"train.json 路径（默认 {DEFAULT_TRAIN_JSON}）")
    build_parser.add_argument("--out", type=Path, default=DEFAULT_LIBRARY_PATH,
                              help=f"样例库输出（默认 {DEFAULT_LIBRARY_PATH}，gitignored）")
    build_parser.add_argument("--limit", type=int, default=None, help="只构建前 N 条（冒烟）")

    retrieve_parser = sub.add_parser("retrieve", help="对剧本冒烟检索（打印样例 ID/病种/分数，零原文）")
    retrieve_parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY_PATH,
                                 help=f"样例库路径（默认 {DEFAULT_LIBRARY_PATH}）")
    retrieve_parser.add_argument("--script", type=Path, required=True, help="剧本 JSON（查询来源）")
    retrieve_parser.add_argument("--k", type=int, default=DEFAULT_K, help=f"检索条数（默认 {DEFAULT_K}）")
    args = parser.parse_args(argv)

    if args.command == "build":
        records = json.loads(Path(args.train_json).read_text(encoding="utf-8"))
        if args.limit is not None:
            records = dict(sorted(records.items())[: args.limit])
        payload = build_library_payload(records, train_json=Path(args.train_json))
        save_library(payload, args.out)
        stats = payload["stats"]
        print(
            f"样例库构建完成：{stats['total']} 条（{len(stats['per_disease'])} 病种）→ {args.out}"
        )
        print(
            "锚点零重叠降 null 统计：" + (
                ", ".join(
                    f"{key}={count}" for key, count in stats["unanchored_field_counts"].items()
                    if count
                ) or "无"
            )
        )
        print("过敏史拆分统计：" + ", ".join(
            f"{rule}={count}" for rule, count in stats["allergy_rules"].items()
        ))
    else:
        library = load_example_library(Path(args.library))
        script = json.loads(Path(args.script).read_text(encoding="utf-8"))
        query = "\n".join(seg["text"] for seg in script["segments"])
        by_id = library.by_id
        hits = library.build_retriever().retrieve(query, args.k)
        print(f"检索 top-{args.k}（查询样本 {script.get('id')}，病种 {script.get('disease')}）：")
        for rank, (example_id, score) in enumerate(hits, start=1):
            example = by_id[example_id]
            print(f"{rank}. {example_id}  {example.disease}  score={score:.4f}")


if __name__ == "__main__":
    main()
