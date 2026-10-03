"""evals 结构化 pass 引擎（票 #39 / spec #31）：一个引擎，两个 adapter。

判定器（evals.score_semantic.SemanticJudge）与核验器（evals.verify_gate.FieldVerifier）
是两个独立 rubric 的结构化 LLM pass，此前的传输解析底座（#27 code review 抽离的本模块
前身）只共享了「调 Ollama 结构化输出 → 解析 {fields:[...]} 信封 → 缓存键 → 崩溃谷填充
→ 重试循环」的叶子函数，底座之上的同序骨架——format schema 构建、双 prompt 组装、
逐项 validator 接线、重试语义（含判定器矛盾处置链）、幂等缓存主循环、think 关键字——
仍各抄一份（约 400 行同序骨架 ×2）。票 #39 把这套骨架收敛为引擎一份：

- ``StructuredPassClient`` —— pass 客户端基座：构造（模型/传输/超时，构造参数与两类
  原实现逐字一致）、单次调用（system+user prompt 组装、format schema、temperature 0、
  think=False）、响应解析（信封 + 逐条校验 + 可选矛盾自洽检查）、重试（失败重试一次；
  矛盾附修正指令重判一次；可归并矛盾按安全方向确定性归并）。adapter 只声明差异面
  （类属性：口吻/错误类型/validator/prompt/schema/版本/超时/矛盾策略）。
- ``ContradictionPolicy`` —— 矛盾处置链配置（判定器专有形态；核验器无矛盾概念 →
  None → 纯重试）。链的执行（隔离→修正重判→安全方向归并）在引擎一处。
- ``VersionedResponseCache`` / ``load_cache_versions`` / ``run_pass`` —— 幂等缓存主循环
  与统一序列化格式（见下「缓存格式」）。
- ``envelope_schema`` / ``field_key_property`` / ``build_system_prompt`` /
  ``render_user_prompt`` —— format schema 的 fields 信封与 field_key 枚举属性、system
  prompt 的共享尾（schema 约束声明）、user prompt 的共享骨架（带编号转写 + 分节头 +
  逐条渲染 + 修正指令尾部 + 崩溃谷填充）。

缓存格式（票 #39 统一决策：一套序列化格式）：多版本分区格式为唯一格式——顶层键为
prompt 版本 → {sample_id: {key, response, merged}}，旧版本分区保留不删不复用。既有
缓存**可迁移**：判定层缓存本就是该格式（judge-v2-cache.json 不动）；核验层旧格式
（verifier-gate-cache.json 的 {"prompt_version": ..., "entries": ...} 单版本形态）读入
时在内存迁移为该版本的分区（条目原样复用，重跑零模型调用），下次写回落统一格式；
条目统一补 merged 键（核验层恒 False，旧条目缺键读取时按 False 处理，不回填改写）。
文件缺失/损坏/异形返回空分区（下次重建）。

公共面（与抽离前行为逐字节一致，均有回归测试锚定——backend/tests/
test_eval_judge_client.py 锚传输底座叶子，backend/tests/test_eval_pass_engine.py 锚
引擎骨架与两 adapter 的 prompt 逐字节冻结母版）：

- ``ChatCallable`` —— 可注入 chat 传输类型（app.ollama_extractor 同型）
- ``default_transport`` —— ollama Client.chat 默认传输（延迟导入）
- ``parse_fields_response`` —— 结构化输出信封解析（错误类型与逐条校验由 adapter 声明，
  错误消息沿用各层「判定层/判定条目」「核验层/核验条目」原口吻）
- ``cache_key`` —— 样本级响应缓存键（prompt 版本由 adapter 传入，键值与历史实现
  逐字节一致，既有 run 目录缓存不失效）
- ``call_with_retry`` —— 重试叶子循环（StructuredPassClient.retry_sample 的底层）
- ``pad_prompt`` / ``PROMPT_CHAR_FLOOR`` / ``PAD_LINE`` —— 服务端崩溃谷规避
  （常量唯一源；score_semantic 的 JUDGE_PROMPT_CHAR_FLOOR / _JUDGE_PAD_LINE 与
  verify_gate 的 PROMPT_CHAR_FLOOR / _PAD_LINE 是本模块常量的别名，沿用既有
  文档与测试锚点）
- ``field_text`` —— 初稿字段值 → 非空文本（原 score_semantic._field_text 升为
  公共 API，核验器与判定器共用）
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Iterable, NamedTuple

from app.extraction import DRAFT_FIELD_KEYS
from evals.output import dump_json
from evals.score import normalize_text

logger = logging.getLogger(__name__)

#: chat 可调用类型（与 app.ollama_extractor 同型）。
ChatCallable = Callable[..., Any]

# ---- 服务端 bug 规避（2026-10-03 实测，Ollama 0.35.0 + qwen3.6:35b-a3b 经隧道） ----
#: prompt 总长（system+user，字符）落入约 2600–4200（~1700–2900 token）区间时，
#: 服务端确定性触发 CUDA illegal memory access（500）；更长 prompt 走多批处理反而
#: 稳定（实测 ≥4200 字符 benign、~5900 字符真实载荷、~9900 字符填充载荷全过，
#: 短/中载荷全崩；think 键与 format 有无均不影响）。规避：user prompt 不足下限时
#: 用无操作指令行确定性填充（pad_prompt，判定语义即 rubric 复述，零数据集原文）。
#: 服务端修复后移除：删本常量、PAD_LINE 与 render_user_prompt 尾部的填充调用即可。
PROMPT_CHAR_FLOOR = 6000
PAD_LINE = "请严格依据转写内容判定，同义改写不改变一致性，未提及的内容判为无转写依据。\n"


def default_transport(base_url: str, timeout_s: float) -> ChatCallable:
    """默认传输：ollama 库 Client.chat（延迟导入，mock 测试无需安装）。"""
    from ollama import Client

    return Client(host=base_url, timeout=timeout_s).chat


def field_text(model_value: object) -> str | None:
    """初稿字段值 → 非空文本（None/空白视为空，同 v1 的 _model_texts 语义）。"""
    text = model_value.get("text") if isinstance(model_value, dict) else None
    if not isinstance(text, str) or normalize_text(text) == "":
        return None
    return text


def cache_key(
    prompt_version: str, model: str, sample_id: str,
    items: list[dict], segments: list[dict],
) -> str:
    """样本级响应缓存键 = sha256(prompt 版本 + 模型 + 样本条目 + 转写内容)。

    转写分段只取 id/speaker/text 三键（产物里的时间码等不进键）。键值必须与
    抽离前两处 ``_cache_key`` 逐字节一致（既有 run 目录缓存不失效），已知输入的
    键值由 test_eval_judge_client 锚定。
    """
    payload = {
        "prompt_version": prompt_version,
        "model": model,
        "sample_id": sample_id,
        "items": items,
        "segments": [
            {k: seg.get(k) for k in ("id", "speaker", "text")} for seg in segments
        ],
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_fields_response(
    response: Any,
    expected_keys: list[str],
    *,
    layer: str,
    entry_label: str,
    error: type[Exception],
    validate_item: Callable[[object, str], dict],
) -> dict[str, dict]:
    """解析结构化输出信封 {fields:[...]} → {field_key: 条目}。

    layer / entry_label 只进错误消息（「判定层/判定条目」「核验层/核验条目」，
    口吻逐字沿用抽离前实现）；error 为该层的响应错误类型；validate_item 为
    逐条防御式校验（各层枚举/形态规则不同）。请求外的未知条目忽略（不改变
    各层权威范围）；缺条目/重复条目/形态不合法抛 error。
    """
    content = getattr(getattr(response, "message", None), "content", None)
    if not isinstance(content, str) or not content.strip():
        raise error(f"{layer}未返回文本内容：{content!r}")
    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        logger.warning("%s输出不是合法 JSON：%r", layer, content[:200])
        raise error(f"{layer}输出不是合法 JSON：{exc}") from exc
    fields = data.get("fields") if isinstance(data, dict) else None
    if not isinstance(fields, list):
        raise error(f"{layer}输出缺少 fields 数组")
    result: dict[str, dict] = {}
    for item in fields:
        key = item.get("field_key") if isinstance(item, dict) else None
        if key not in expected_keys:
            continue  # 请求外的未知条目：忽略（权威范围由各层代码决定）
        if key in result:
            raise error(f"字段 {key} 的{entry_label}重复")
        result[key] = validate_item(item, key)
    missing = [key for key in expected_keys if key not in result]
    if missing:
        raise error(f"{layer}缺条目：{('、'.join(missing))}")
    return result


def call_with_retry(
    call: Callable[[], Any],
    *,
    attempts: int,
    on_error: Callable[[Exception], None] | None = None,
) -> Any:
    """重试骨架：最多 attempts 次调用 call()，异常经 on_error 处置后进入下一次，
    全部失败抛最后异常。

    on_error 用于记日志或为下一次调用准备修正上下文（矛盾修正指令经闭包
    可变状态传递，见 StructuredPassClient.retry_sample）；「重试一次还是附修正
    指令重判」的策略差异归 StructuredPassClient 的矛盾策略配置，本函数只提供
    统一的尝试循环。
    """
    last_exc: Exception | None = None
    for _ in range(attempts):
        try:
            return call()
        except Exception as exc:  # 传输/解析/结构失败一律进入下一次尝试
            last_exc = exc
            if on_error is not None:
                on_error(exc)
    assert last_exc is not None
    raise last_exc


def pad_prompt(text: str, system_len: int) -> str:
    """服务端崩溃谷规避：system+user 总长不足下限时用无操作指令行确定性填充。

    见 PROMPT_CHAR_FLOOR 注释；服务端修复后随常量一并移除。
    """
    deficit = PROMPT_CHAR_FLOOR - system_len - len(text)
    if deficit > 0:
        text += "\n" + PAD_LINE * (deficit // len(PAD_LINE) + 1)
    return text


# ---- 结构化 pass 引擎（票 #39：判定器/核验器之上的骨架收敛为一份） ----


def envelope_schema(item_schema: dict) -> dict:
    """结构化输出契约的 fields 信封（判定/核验共用骨架）：{fields:[逐条]}。"""
    return {
        "type": "object",
        "properties": {"fields": {"type": "array", "items": item_schema}},
        "required": ["fields"],
        "additionalProperties": False,
    }


def field_key_property() -> dict:
    """条目 schema 的 field_key 属性（枚举 = 初稿八字段键，两 adapter 共用）。"""
    return {"type": "string", "enum": list(DRAFT_FIELD_KEYS)}


#: system prompt 共享尾：两 adapter 的 rubric 之后接同一句 schema 约束声明 + schema 本体。
SCHEMA_TAIL = "每个传入字段恰好输出一条判定（fields 数组），输出严格遵守以下 JSON Schema：\n"


def build_system_prompt(rubric: str, schema: dict) -> str:
    """system prompt = adapter 的 rubric + 共享尾（schema 约束声明 + schema JSON）。"""
    return rubric + SCHEMA_TAIL + json.dumps(schema, ensure_ascii=False, indent=2)


def render_user_prompt(
    segments: list[dict],
    section_header: str,
    render_item: Callable[[dict], str],
    items: list[dict],
    system_len: int,
    correction: str | None = None,
) -> str:
    """user prompt 共享骨架：带编号转写 + 分节头 + 逐条渲染 + 修正指令 + 崩溃谷填充。

    render_item 为 adapter 的单条渲染（返回首行后的多行块，缩进由 adapter 控制）；
    correction 非空时附在尾部（矛盾后的修正指令，长度计入崩溃谷填充的抵扣——
    填充在修正指令之后按总长补足）。
    """
    lines = ["【问诊转写】"]
    for seg in segments:
        lines.append(f"[{seg.get('id')}] {seg.get('speaker')}: {seg.get('text')}")
    lines += ["", section_header]
    for idx, item in enumerate(items, 1):
        lines.append(f"{idx}. {render_item(item)}")
    text = "\n".join(lines)
    if correction:
        text += "\n\n" + correction
    return pad_prompt(text, system_len)  # 崩溃谷填充（见 PROMPT_CHAR_FLOOR）


@dataclass(frozen=True)
class ContradictionPolicy:
    """矛盾处置链配置（判定器专有形态；核验器无矛盾概念 → None → 纯重试）。

    error 为该层的矛盾异常类型，构造签名 ``(errors, result)``：errors 为
    [(矛盾说明, 可否安全归并)] 列表，result 为已解析条目（重判/归并链要用）。
    链的执行在引擎 ``StructuredPassClient.retry_sample`` 一处：自洽检查在
    _parse_response 出口（结构合法但语义矛盾 → 抛 error）；重试时附
    correction(矛盾说明)（temperature 0 的第二次调用）；重判后仍矛盾且全部
    可归并 → merge(result) 按安全方向确定性归并，含不可归并 → 抛出（上层按
    层策略降级该样本或中止整批）。log_subject / safe_direction 只进日志口吻。
    """

    error: type[Exception]
    find_errors: Callable[[dict[str, dict]], list[tuple[str, bool]]]
    correction: Callable[[list[str]], str]
    merge: Callable[[dict[str, dict]], dict[str, dict]]
    log_subject: str  # 矛盾对象（日志口吻，如「依据/严重度」）
    safe_direction: str  # 归并方向说明（日志与各层 rules 同源口径）


class StructuredPassClient:
    """结构化 pass 客户端基座：骨架一份，adapter 只声明差异面。

    构造参数与两类原实现逐字一致（model / base_url / transport / timeout_s，
    默认值由 adapter 子类 __init__ 各自保留）；单次调用（call_sample）、响应解析
    （_parse_response，信封 + 逐条校验 + 可选矛盾自洽检查）、重试（retry_sample，
    含矛盾处置链）全部在此实现。adapter 子类声明：

    - ``LAYER`` / ``ENTRY_LABEL`` —— 错误消息口吻（「判定层/判定条目」等）
    - ``RESPONSE_ERROR`` —— 该层的响应错误类型
    - ``VALIDATE_ITEM`` —— 单条响应的防御式校验（各层枚举/形态规则）
    - ``SYSTEM_PROMPT`` / ``FORMAT_SCHEMA`` —— rubric 与输出契约（经共享骨架组装）
    - ``SECTION_HEADER`` / ``RENDER_ITEM`` —— user prompt 分节头与单条渲染
    - ``PROMPT_VERSION`` / ``TIMEOUT_S`` / ``ATTEMPTS`` —— 缓存键参与项与调用参数
    - ``CONTRADICTION`` —— 矛盾处置链配置（None = 纯重试）
    """

    LAYER: ClassVar[str]
    ENTRY_LABEL: ClassVar[str]
    RESPONSE_ERROR: ClassVar[type[Exception]]
    VALIDATE_ITEM: ClassVar[Callable[[object, str], dict]]
    SYSTEM_PROMPT: ClassVar[Callable[[], str]]
    FORMAT_SCHEMA: ClassVar[Callable[[], dict]]
    SECTION_HEADER: ClassVar[str]
    RENDER_ITEM: ClassVar[Callable[[dict], str]]
    PROMPT_VERSION: ClassVar[str]
    TIMEOUT_S: ClassVar[float]
    ATTEMPTS: ClassVar[int] = 2
    CONTRADICTION: ClassVar[ContradictionPolicy | None] = None

    def __init__(
        self,
        model: str,
        base_url: str,
        transport: ChatCallable | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.transport = transport
        self._timeout_s = timeout_s
        self.call_count = 0

    def call_sample(
        self, items: list[dict], segments: list[dict],
        correction: str | None = None,
    ) -> dict[str, dict]:
        """一次结构化调用 → {field_key: 条目}（请求的字段键必须恰好各有一条）。

        items 为空直接返回空映射（零调用）；传输未注入时按 base_url/timeout 惰性
        构建默认传输。correction 非空时附在 user prompt 尾部（矛盾后的修正指令，
        重判用，temperature 0 允许这第二次调用）。请求外的未知条目忽略；缺条目/
        重复条目/形态不合法抛该层 RESPONSE_ERROR；配置了矛盾策略且语义矛盾时抛
        该层矛盾异常（子类——结构合法，携已解析条目供重判/归并链处置）。
        """
        if not items:
            return {}
        if self.transport is None:
            self.transport = default_transport(
                self.base_url, self._timeout_s or self.TIMEOUT_S
            )
        system_prompt = self.SYSTEM_PROMPT()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": render_user_prompt(
                        segments, self.SECTION_HEADER, self.RENDER_ITEM, items,
                        len(system_prompt), correction,
                    ),
                },
            ],
            "format": self.FORMAT_SCHEMA(),
            "options": {"temperature": 0},
            # think=False 关思考提速。**与 ADR-0006 附注相左，按判定/核验场景证据
            # 维持**（docs/agents/domain.md「Flag ADR conflicts」格式；票 #39 起
            # think 关键字与本对照注释单处维护于引擎）：附注（2026-10-02 真机修正）
            # 告诫的是**抽取场景**——think=False 与 format 组合在部分 Ollama 版本会
            # 破坏 format，故抽取请求不带 think 键；判定（evals.score_semantic）与
            # 核验（evals.verify_gate）场景证据面不同：#19（qwen3:8b）2/2 安全 +
            # 判定层 35B 调用 60+ 次（judge-v1 三 run 与 judge-v2 重评）与核验层
            # verify-v1/verify-v2 两臂 35B（各 20 样本批）零 format 破坏、结构化
            # 输出全部合法解析。若 Ollama 升级后判定/核验输出 JSON 解析失败率抬头，
            # 按本注重开该组合决策。
            "think": False,
        }
        self.call_count += 1
        response = self.transport(**kwargs)
        return self._parse_response(response, [item["field_key"] for item in items])

    def retry_sample(
        self, items: list[dict], segments: list[dict]
    ) -> tuple[dict[str, dict], bool]:
        """重试语义单源：失败重试一次；矛盾附修正指令重判一次；仍矛盾按安全方向归并。

        返回 (条目映射, 归并标记)。传输/结构失败重试后仍失败、或含不可归并矛盾
        重判后仍失败 → 抛最后异常（上层按层策略处置：判定器只降级该样本、核验器
        中止整批，见 run_pass 的 on_sample_failure 钩子）；可归并矛盾重判后仍矛盾 →
        CONTRADICTION.merge 按安全方向确定性归并。无矛盾策略（核验器）退化为纯
        重试。尝试循环走 call_with_retry：矛盾修正指令经闭包可变状态传给下一次调用。
        """
        policy = self.CONTRADICTION
        correction: str | None = None

        def call() -> dict[str, dict]:
            return self.call_sample(items, segments, correction=correction)

        def on_error(exc: Exception) -> None:
            nonlocal correction
            if policy is not None and isinstance(exc, policy.error):
                correction = policy.correction([message for message, _ in exc.errors])
                logger.warning(
                    "%s%s自相矛盾（将附修正指令重判）：%s",
                    self.LAYER, policy.log_subject, exc,
                )
            else:
                logger.warning("%s调用失败（将重试）：%s", self.LAYER, exc)

        try:
            return call_with_retry(
                call, attempts=self.ATTEMPTS, on_error=on_error
            ), False
        except Exception as exc:
            # 全部尝试用尽仍矛盾：可归并（有安全方向）→ 确定性归并；不可归并 →
            # 抛出，上层按层策略处置。
            if (
                policy is not None
                and isinstance(exc, policy.error)
                and all(mergeable for _, mergeable in exc.errors)
            ):
                logger.warning(
                    "重判后仍矛盾，按安全方向确定性归并（%s）：%s",
                    policy.safe_direction, exc,
                )
                return policy.merge(exc.result), True
            raise

    @classmethod
    def _parse_response(cls, response: Any, expected_keys: list[str]) -> dict[str, dict]:
        # 信封解析（口吻/错误类型/逐条校验经 adapter 配置注入）+ 可选矛盾自洽
        # 检查（配置了矛盾策略的 pass 在结构合法之外再验语义自洽，矛盾携已解析
        # 条目抛该层矛盾异常，走 retry_sample 的重判/归并链）。
        result = parse_fields_response(
            response, expected_keys,
            layer=cls.LAYER, entry_label=cls.ENTRY_LABEL,
            error=cls.RESPONSE_ERROR, validate_item=cls.VALIDATE_ITEM,
        )
        policy = cls.CONTRADICTION
        if policy is not None:
            errors = policy.find_errors(result)
            if errors:
                raise policy.error(errors, result)
        return result


# ---- 幂等缓存（票 #39：一套序列化格式 = 多版本分区，旧单版本格式读入即迁移） ----


def load_cache_versions(path: Path) -> dict[str, dict]:
    """读响应缓存文件 → {prompt_version: {sample_id: 条目}}（多版本分区并存）。

    缓存按版本隔离（旧版本条目保留不删、不复用）：版本递增后旧分区原样
    留在文件里，pass 只读写当前版本分区。兼容旧单版本格式
    （{"prompt_version": ..., "entries": ...}，判定层 judge-v1 及以前与核验层
    verifier-gate-cache.json 的历史形态）：整体迁移为该版本的分区——既有缓存
    可迁移（重跑零模型调用），不可迁移（文件缺失/损坏/异形）返回空（下次重建）。
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    if isinstance(raw.get("prompt_version"), str) and isinstance(raw.get("entries"), dict):
        return {raw["prompt_version"]: raw["entries"]}
    return {
        key: value for key, value in raw.items()
        if isinstance(key, str) and isinstance(value, dict)
    }


class VersionedResponseCache:
    """样本级响应缓存（幂等载体）：多版本分区格式的读写句柄。

    条目 = {sample_id: {key, response, merged}}（key 为 cache_key 实算值；merged
    为统一条目键，核验层恒 False，旧格式条目缺键读取时按 False 处理、不回填
    改写）。flush 落盘时重读既有文件：其他版本分区原样保留，当前版本分区 =
    已载入分区 ∪ 本次新记条目（refresh 时从头写——当前版本旧条目不复用即弃）；
    无新条目且非 force 时不写（判定器语义：全部失败不落缓存文件）；force 供
    核验器语义（门控产物目录恒带缓存文件，即使零条目）。
    """

    def __init__(self, path: Path, prompt_version: str, *, refresh: bool = False) -> None:
        self.path = Path(path)
        self.prompt_version = prompt_version
        self._partition: dict[str, dict] = (
            {} if refresh else load_cache_versions(self.path).get(prompt_version, {})
        )
        self._out: dict[str, dict] = {}

    def lookup(self, sample_id: str, key: str) -> dict | None:
        """命中既有条目（已载入分区或本次已记条目；键不匹配/版本外 → None）。"""
        for source in (self._out, self._partition):
            hit = source.get(sample_id)
            if isinstance(hit, dict) and hit.get("key") == key:
                return hit
        return None

    def record(self, sample_id: str, entry: dict) -> None:
        """记一条待写条目（成功样本的新条目，或命中条目原样写回）。"""
        self._out[sample_id] = entry

    def flush(self, *, force: bool = False) -> None:
        """落盘当前版本分区（旧分区原样保留；无新条目且非 force 时不写）。"""
        if not (self._out or force):
            return
        versions = load_cache_versions(self.path)
        versions[self.prompt_version] = {**self._partition, **self._out}
        dump_json(self.path, versions)


class PassOutcome(NamedTuple):
    """一次 pass 的逐样本结果（判定/核验共用形态）。"""

    judged: dict[str, dict[str, dict]]  # {sample_id: {field_key: 条目}}
    merged_flags: dict[str, bool]       # {sample_id: 是否经安全方向归并}
    degraded: dict[str, str]            # {sample_id: 降级原因}（仅降级模式）
    last_failure: Exception | None      # 最后一次样本失败（整批退化判定用）


def run_pass(
    client: StructuredPassClient,
    samples: Iterable[tuple[str, list[dict], list[dict]]],
    *,
    cache: VersionedResponseCache | None = None,
    on_sample_failure: Callable[[str, Exception], str] | None = None,
) -> PassOutcome:
    """幂等缓存主循环：逐样本（命中缓存零调用，否则调 pass 客户端）。

    samples 逐项 (sample_id, items, segments)，items 为空跳过（零调用）。每样本
    先查缓存（键 = cache_key(prompt 版本, 模型, 样本条目, 转写)），未命中调
    client.retry_sample（重试/矛盾处置链在引擎客户端一处）。失败处置经
    on_sample_failure 钩子分层：返回字符串 = 样本级降级（记 degraded 与
    last_failure、不写缓存该样本，继续整批——判定器语义）；抛异常 = 中止整批
    （核验器语义，钩子里抛层错误）；None = 失败原样上抛。成功与命中条目都记入
    缓存（flush 由调用方在合适时机执行：判定器判定阶段后、核验器产物写完后）。
    """
    judged: dict[str, dict[str, dict]] = {}
    merged_flags: dict[str, bool] = {}
    degraded: dict[str, str] = {}
    last_failure: Exception | None = None
    for sample_id, items, segments in samples:
        if not items:
            continue
        key = cache_key(client.PROMPT_VERSION, client.model, sample_id, items, segments)
        hit = cache.lookup(sample_id, key) if cache is not None else None
        if hit is not None:
            judged[sample_id] = hit["response"]
            merged_flags[sample_id] = bool(hit.get("merged"))
            cache.record(sample_id, hit)
            continue
        try:
            response, merged = client.retry_sample(items, segments)
        except Exception as exc:
            if on_sample_failure is None:
                raise
            degraded[sample_id] = on_sample_failure(sample_id, exc)
            last_failure = exc
            logger.warning("样本 %s 失败（仅降级该样本）：%s", sample_id, exc)
            continue
        judged[sample_id] = response
        merged_flags[sample_id] = merged
        if cache is not None:
            cache.record(
                sample_id, {"key": key, "response": response, "merged": merged}
            )
    return PassOutcome(judged, merged_flags, degraded, last_failure)
