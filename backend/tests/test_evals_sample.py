"""IMCS-21 采样器测试：分层抽样、确定性、剧本/gold 产物。

合成夹具按真实 dev.json 结构构造（实测 833 条：顶层为 {id: record} 映射，
record 含 diagnosis（10 种儿科疾病）/dialogue（sentence_id、speaker、
sentence）/report（每条 2 份六字段报告）等字段）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.sample import main, select_records, write_products

DISEASES = [
    "上呼吸道感染",
    "小儿便秘",
    "小儿发热",
    "小儿咳嗽",
    "小儿感冒",
    "小儿支气管炎",
    "小儿支气管肺炎",
    "小儿消化不良",
    "小儿腹泻",
    "新生儿黄疸",
]


def make_dev_json(path: Path, diseases: list[str], per_disease: int = 4) -> Path:
    """按真实 dev.json 结构生成合成数据集。"""
    data: dict[str, dict] = {}
    for disease_index, disease in enumerate(diseases):
        for n in range(per_disease):
            source_id = f"{1000 + disease_index:04d}{n:05d}"
            data[source_id] = {
                "diagnosis": disease,
                "self_report": f"{disease}自述{n}",
                "dialogue": [
                    {
                        "sentence_id": "1",
                        "speaker": "医生",
                        "sentence": f"{disease}第{n}条：哪里不舒服？",
                        "dialogue_act": "Request-Symptom",
                        "BIO_label": "O",
                    },
                    {
                        "sentence_id": "2",
                        "speaker": "患者",
                        "sentence": f"{disease}第{n}条：不舒服说明{n}。",
                        "dialogue_act": "Tell-Symptom",
                        "BIO_label": "O",
                    },
                ],
                "report": [
                    {
                        "主诉": f"{disease}主诉{n}（第一份）",
                        "现病史": f"{disease}现病史{n}（第一份）",
                        "辅助检查": "暂缺。",
                        "既往史": "不详。",
                        "诊断": f"{disease}。",
                        "建议": "观察。",
                    },
                    {
                        "主诉": f"{disease}主诉{n}（第二份）",
                        "现病史": f"{disease}现病史{n}（第二份）",
                        "辅助检查": "暂缺。",
                        "既往史": "不详。",
                        "诊断": f"{disease}。",
                        "建议": "复诊。",
                    },
                ],
            }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def dev_json(tmp_path: Path) -> Path:
    return make_dev_json(tmp_path / "dev.json", DISEASES)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_select_covers_every_disease_two_each(dev_json):
    records = load(dev_json)

    selected = select_records(records, per_disease=2, seed=21)

    assert len(selected) == 20
    # 每种疾病恰好 2 条
    by_disease: dict[str, int] = {}
    for item in selected:
        by_disease[item["disease"]] = by_disease.get(item["disease"], 0) + 1
    assert by_disease == {disease: 2 for disease in DISEASES}
    # 采样 id 全体唯一、顺序编号
    ids = [item["sample_id"] for item in selected]
    assert len(set(ids)) == 20
    assert ids[0] == "imcs21-dev-0001"
    assert ids[-1] == "imcs21-dev-0020"
    # source_id 溯源到数据集
    for item in selected:
        assert item["source_id"] in records


def test_select_same_seed_is_identical(dev_json):
    records = load(dev_json)

    first = select_records(records, per_disease=2, seed=21)
    second = select_records(records, per_disease=2, seed=21)

    assert first == second


def test_select_different_seed_changes_selection(dev_json):
    records = load(dev_json)

    first = select_records(records, per_disease=2, seed=21)
    second = select_records(records, per_disease=2, seed=22)

    assert [item["source_id"] for item in first] != [item["source_id"] for item in second]


def test_select_raises_when_disease_has_too_few_candidates(dev_json):
    records = load(dev_json)
    records[next(iter(records))]["diagnosis"] = "稀有病"  # 拆出只有 1 条的疾病

    with pytest.raises(ValueError) as exc_info:
        select_records(records, per_disease=2, seed=21)

    assert "稀有病" in str(exc_info.value)


def test_write_products_creates_scripts_and_gold(dev_json, tmp_path):
    records = load(dev_json)
    selected = select_records(records, per_disease=2, seed=21)

    write_products(selected, tmp_path)

    scripts = sorted((tmp_path / "scripts").glob("*.json"))
    golds = sorted((tmp_path / "gold").glob("*.json"))
    assert len(scripts) == 20
    assert len(golds) == 20
    assert [p.stem for p in scripts] == [item["sample_id"] for item in sorted(selected, key=lambda i: i["sample_id"])]

    sample = load(scripts[0])
    source = records[sample["source_id"]]
    # 剧本分段按对话顺序携带 speaker/sentence
    assert sample["disease"] == source["diagnosis"]
    assert sample["segments"] == [
        {"speaker": utt["speaker"], "text": utt["sentence"]} for utt in source["dialogue"]
    ]

    gold = load(golds[0])
    assert gold["id"] == sample["id"]
    assert gold["source_id"] == sample["source_id"]
    # gold 取第 1 份报告，六字段逐字保留
    assert gold["report"] == source["report"][0]
    assert gold["report"] != source["report"][1]


def test_write_products_same_input_twice_byte_identical(dev_json, tmp_path):
    records = load(dev_json)
    selected = select_records(records, per_disease=2, seed=21)

    write_products(selected, tmp_path / "run1")
    write_products(selected, tmp_path / "run2")

    run1 = sorted(p.relative_to(tmp_path / "run1") for p in (tmp_path / "run1").rglob("*.json"))
    run2 = sorted(p.relative_to(tmp_path / "run2") for p in (tmp_path / "run2").rglob("*.json"))
    assert run1 == run2
    for rel in run1:
        assert (tmp_path / "run1" / rel).read_bytes() == (tmp_path / "run2" / rel).read_bytes()


def test_main_samples_from_dev_json_without_clone(dev_json, tmp_path):
    """CLI 主流程（--dev-json 直指数据文件，跳过克隆步）：两次运行逐字节一致。"""
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    main(["--dev-json", str(dev_json), "--out", str(out1), "--seed", "21"])
    main(["--dev-json", str(dev_json), "--out", str(out2), "--seed", "21"])

    files1 = sorted(p.relative_to(out1) for p in out1.rglob("*.json"))
    files2 = sorted(p.relative_to(out2) for p in out2.rglob("*.json"))
    assert len(files1) == 40  # 20 剧本 + 20 gold
    assert files1 == files2
    for rel in files1:
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes()


# ---- 确认批独立采样集（#30）：前缀参数化，不触碰既有 20 条 dev 集 ----


@pytest.fixture
def dev_json_rich(tmp_path: Path) -> Path:
    """每病 12 条候选的合成 dev.json（供每病抽 10 的确认集测试）。"""
    return make_dev_json(tmp_path / "dev-rich.json", DISEASES, per_disease=12)


def test_select_custom_prefix_renumbers_from_one(dev_json):
    """自定义前缀：sample_id 以前缀区分、从 0001 重新编号，同参数两次生成一致。"""
    records = load(dev_json)

    confirm = select_records(records, per_disease=3, seed=21, prefix="imcs21-confirm")

    ids = [item["sample_id"] for item in confirm]
    assert ids[0] == "imcs21-confirm-0001"
    assert ids[-1] == "imcs21-confirm-0030"
    assert len(set(ids)) == 30
    assert select_records(records, per_disease=3, seed=21, prefix="imcs21-confirm") == confirm
    # 前缀不影响抽样本身：同 seed 同 per_disease 的 source_id 与默认前缀一致
    default = select_records(records, per_disease=3, seed=21)
    assert [i["source_id"] for i in confirm] == [i["source_id"] for i in default]


def test_confirm_set_disjoint_ids_and_fixed_overlap_with_dev20(dev_json_rich):
    """确认集（10 病种 × 10）与既有 20 条 dev 集：ID 空间不相交、病种均衡、
    source_id 重叠为 seed 决定的确定值（非前缀稳定：确认集不是 dev 集的扩集）。"""
    records = load(dev_json_rich)

    dev20 = select_records(records, per_disease=2, seed=21)
    confirm = select_records(records, per_disease=10, seed=21, prefix="imcs21-confirm")

    assert len(confirm) == 100
    assert not ({i["sample_id"] for i in dev20} & {i["sample_id"] for i in confirm})
    by_disease: dict[str, int] = {}
    for item in confirm:
        by_disease[item["disease"]] = by_disease.get(item["disease"], 0) + 1
    assert by_disease == {disease: 10 for disease in DISEASES}
    # 重叠数固定（同 seed 确定性）且小于 20：dev 集并非确认集子集
    overlap = {i["source_id"] for i in dev20} & {i["source_id"] for i in confirm}
    assert len(overlap) == 16
    assert select_records(records, per_disease=10, seed=21, prefix="imcs21-confirm") == confirm


def test_main_prefix_writes_isolated_directory(dev_json_rich, tmp_path):
    """CLI --prefix + 独立 --out：确认集产物只落新目录，两次运行逐字节一致。"""
    out1 = tmp_path / "confirm1"
    out2 = tmp_path / "confirm2"
    argv = [
        "--dev-json", str(dev_json_rich), "--seed", "21",
        "--per-disease", "10", "--prefix", "imcs21-confirm",
    ]

    main([*argv, "--out", str(out1)])
    main([*argv, "--out", str(out2)])

    files1 = sorted(p.relative_to(out1) for p in out1.rglob("*.json"))
    files2 = sorted(p.relative_to(out2) for p in out2.rglob("*.json"))
    assert len(files1) == 200  # 100 剧本 + 100 gold
    assert files1[0].name == "imcs21-confirm-0001.json"
    assert files1 == files2
    for rel in files1:
        assert (out1 / rel).read_bytes() == (out2 / rel).read_bytes()
    # 目录内只有确认集：无默认前缀文件混入
    assert all(p.name.startswith("imcs21-confirm-") for p in out1.rglob("*.json"))


def test_main_on_real_dev_json_if_cloned(tmp_path):
    """集成测试：本机已克隆 imcs21 时，真实 dev.json 分层抽 10 疾病 × 2。"""
    real_dev = Path(__file__).resolve().parent.parent / "evals" / "data" / "imcs21" / "dataset" / "dev.json"
    if not real_dev.is_file():
        pytest.skip(f"未克隆 imcs21（{real_dev} 不存在），跳过真实数据集成")

    out = tmp_path / "out"
    main(["--dev-json", str(real_dev), "--out", str(out), "--seed", "21"])

    scripts = list((out / "scripts").glob("*.json"))
    golds = list((out / "gold").glob("*.json"))
    assert len(scripts) == 20
    assert len(golds) == 20
    diseases = {load(p)["disease"] for p in scripts}
    assert len(diseases) == 10
    assert {load(p)["report"]["诊断"] for p in golds}  # gold 六字段可读
