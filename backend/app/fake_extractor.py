from __future__ import annotations

from app.extraction import Draft, DraftFieldValue, TranscriptSegmentWithId
from app.template import DRAFT_FIELD_KEYS

# 每字段的确定性规则：(允许的说话人, [(关键词组, 固定样例内容), ...])
# 规则按序匹配：第一条有分段命中的规则生效，锚点为命中该规则关键词的分段 ID。
# 未命中任何规则的字段输出 None（对话未提及，ADR-0004）。
_RULES: dict[str, tuple[tuple[str, ...], list[tuple[tuple[str, ...], str]]]] = {
    "chief_complaint": (
        ("患者",),
        [
            (("咳嗽", "咳"), "咳嗽1周，伴低热"),
            (("疼", "痛"), "头痛3天"),
            (("发烧", "发热", "烧"), "发热1天"),
            (("不舒服", "难受"), "全身不适1天"),
        ],
    ),
    "present_illness": (
        ("患者",),
        [
            (("咳嗽", "烧", "热", "痰", "体温"), "咳嗽1周，夜间为重，少量白痰，伴低热"),
            (("疼", "痛"), "疼痛持续3天，进行性加重"),
            (("腹泻", "恶心", "呕吐", "乏力"), "消化道症状1天，伴乏力"),
        ],
    ),
    "past_history": (
        ("患者",),
        [
            (("高血压",), "高血压病史"),
            (("糖尿病",), "2型糖尿病病史"),
            (("既往", "慢性", "手术", "心脏病", "肝炎", "结核"), "既往慢性病史"),
        ],
    ),
    "allergy_history": (
        ("患者",),
        [
            (("青霉素",), "青霉素过敏"),
            (("过敏", "皮试"), "有药物过敏史"),
        ],
    ),
    "physical_examination": (
        ("医生",),
        [
            (("查体", "量", "听", "咽", "压", "肿", "血压", "脉搏", "体温", "肺部"),
             "体温37.8℃，双肺听诊未闻及明显干湿啰音"),
        ],
    ),
    "auxiliary_examination": (
        ("医生",),
        [
            (("血常规", "尿常规", "胸片", "拍片", "X线", "CT", "B超", "心电图", "化验"),
             "已完善相关辅助检查，结果见转写"),
        ],
    ),
    "diagnosis": (
        ("医生",),
        [
            (("支气管炎",), "急性支气管炎"),
            (("感染", "感冒", "考虑", "诊断"), "急性上呼吸道感染"),
        ],
    ),
    "treatment_plan": (
        ("医生",),
        [
            (("处方", "开", "药", "建议", "复查", "复诊", "多喝水", "休息", "随访"),
             "对症治疗，必要时复诊"),
        ],
    ),
}


class FakeExtractor:
    """假 Extractor：不调用任何模型，按确定性关键词规则生成初稿字段值与锚点。

    锚点只指向输入中真实存在的转写分段 ID；未命中关键词的字段输出 None。
    用于行走骨架联调与测试；真实 LLM 抽取在后续票替换同一 Extractor 端口。
    """

    def extract(self, segments: list[TranscriptSegmentWithId]) -> Draft:
        fields: dict[str, DraftFieldValue | None] = {}
        for key in DRAFT_FIELD_KEYS:
            speakers, rules = _RULES[key]
            candidates = [seg for seg in segments if seg.speaker in speakers]
            fields[key] = self._first_match(candidates, rules)
        return Draft(fields)

    @staticmethod
    def _first_match(
        candidates: list[TranscriptSegmentWithId], rules: list[tuple[tuple[str, ...], str]]
    ) -> DraftFieldValue | None:
        for keywords, sample_text in rules:
            hits = [seg for seg in candidates if any(kw in seg.text for kw in keywords)]
            if hits:
                return DraftFieldValue(
                    text=sample_text,
                    anchor_segment_ids=tuple(seg.id for seg in hits),
                )
        return None
