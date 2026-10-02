"""IMCS-21 采样命令：克隆数据集 → dev.json 固定随机种子分层抽样 → 剧本 + gold。

数据集：IMCS-21（中文互联网医患问诊对话，4116 段、10 种儿科疾病，带句级
说话人标注与六字段病历报告 gold）。dev 划分 833 条。
论文引用：IMCS21 基线与数据集说明见 Bioinformatics 2022,
doi:10.1093/bioinformatics/btac817（数据仓库无 LICENSE 文件，README 要求
引用论文；故采样产物不入版本库，按需在本机生成）。

用法（在 backend/ 目录）：

    .venv/bin/python -m evals.sample                # 默认 seed=21，10 疾病 × 2 = 20 条
    .venv/bin/python -m evals.sample --seed 42 --per-disease 3

产物落 gitignored 目录（默认 backend/evals/data/）：
  - scripts/<sample_id>.json  剧本（转写分段来源，speaker/text 按对话顺序）
  - gold/<sample_id>.json     gold 副本（每条 2 份报告取第 1 份，六字段逐字保留）
  - imcs21/                   数据集浅克隆（dev.json 来源）

同 seed 两次运行产物逐字节一致（determinism 有测试钉住）。
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from pathlib import Path

from evals.output import dump_json

DEFAULT_REPO_URL = "https://github.com/lemuria-wchen/imcs21"
DEFAULT_SEED = 21
DEFAULT_PER_DISEASE = 2
_SAMPLE_ID_PREFIX = "imcs21-dev"


def select_records(
    records: dict[str, dict], *, per_disease: int, seed: int,
    prefix: str = _SAMPLE_ID_PREFIX,
) -> list[dict]:
    """按疾病分层抽样：疾病名排序遍历，每病取 per_disease 条（seeded）。

    records 为 dev.json 顶层 {source_id: record} 映射；返回按 (疾病, 抽样)
    顺序排列的条目列表，含 sample_id / source_id / disease / record。
    prefix 只影响 sample_id 前缀（#30 确认批用独立前缀区分采样集，从 0001
    重新编号），不影响抽样本身（同 seed 同 per_disease 的 source_id 与默认
    前缀一致）。
    """
    by_disease: dict[str, list[str]] = {}
    for source_id, record in records.items():
        by_disease.setdefault(record["diagnosis"], []).append(source_id)
    for source_ids in by_disease.values():
        source_ids.sort()  # 候选按 source_id 排序，保证 seed 语义稳定

    rng = random.Random(seed)
    selected: list[dict] = []
    for disease in sorted(by_disease):  # 疾病按名称排序，遍历顺序确定
        source_ids = by_disease[disease]
        if len(source_ids) < per_disease:
            raise ValueError(
                f"疾病「{disease}」候选只有 {len(source_ids)} 条，不足每病抽样数 "
                f"{per_disease}，无法完成分层抽样"
            )
        for source_id in rng.sample(source_ids, per_disease):
            selected.append(
                {
                    "sample_id": f"{prefix}-{len(selected) + 1:04d}",
                    "source_id": source_id,
                    "disease": disease,
                    "record": records[source_id],
                }
            )
    return selected


def write_products(selected: list[dict], out_dir: Path) -> None:
    """把选中条目写成剧本与 gold 副本（确定性序列化，无时间戳）。"""
    scripts_dir = out_dir / "scripts"
    gold_dir = out_dir / "gold"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)
    for item in selected:
        record = item["record"]
        script = {
            "id": item["sample_id"],
            "source_id": item["source_id"],
            "disease": item["disease"],
            "segments": [
                {"speaker": utt["speaker"], "text": utt["sentence"]} for utt in record["dialogue"]
            ],
        }
        reports = record.get("report") or []
        if not reports:
            raise ValueError(f"源数据 {item['source_id']} 缺少 report，无法生成 gold")
        gold = {
            "id": item["sample_id"],
            "source_id": item["source_id"],
            "disease": item["disease"],
            "report": reports[0],  # 每条 2 份报告，取第 1 份为 gold
        }
        dump_json(scripts_dir / f"{item['sample_id']}.json", script)
        dump_json(gold_dir / f"{item['sample_id']}.json", gold)


def _ensure_dev_json(dev_json: Path | None, clone_dir: Path, repo_url: str) -> Path:
    """返回可用的 dev.json 路径：显式指定优先，否则克隆/复用数据集仓库。"""
    if dev_json is not None:
        if not dev_json.is_file():
            raise FileNotFoundError(f"指定的 dev.json 不存在：{dev_json}")
        return dev_json
    if not (clone_dir / "dataset" / "dev.json").is_file():
        if clone_dir.exists():
            shutil.rmtree(clone_dir)  # 清掉不完整/损坏的克隆后重试
        print(f"克隆 {repo_url} → {clone_dir}")
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(clone_dir)], check=True
        )
    return clone_dir / "dataset" / "dev.json"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="evals.sample",
        description="IMCS-21 分层采样：克隆数据集 → dev.json 抽 10 疾病 × N → 剧本 + gold",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子（默认 21）")
    parser.add_argument(
        "--per-disease", type=int, default=DEFAULT_PER_DISEASE, help="每疾病抽样条数（默认 2）"
    )
    parser.add_argument(
        "--prefix", default=_SAMPLE_ID_PREFIX,
        help=f"sample_id 前缀（默认 {_SAMPLE_ID_PREFIX}）。#30 确认批等独立采样集用"
             "独立前缀（如 imcs21-confirm）区分 ID 空间；配合 --out 独立目录使用，"
             "避免与默认 dev 集混批（evals.run 按剧本目录全量 glob）",
    )
    data_dir = Path(__file__).resolve().parent / "data"
    parser.add_argument("--out", type=Path, default=data_dir, help="产物目录（默认 evals/data）")
    parser.add_argument(
        "--clone-dir", type=Path, default=None, help="数据集克隆目录（默认 <out>/imcs21）"
    )
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="IMCS-21 仓库地址")
    parser.add_argument(
        "--dev-json", type=Path, default=None, help="直接指定 dev.json（跳过克隆，供测试）"
    )
    args = parser.parse_args(argv)

    clone_dir = args.clone_dir or args.out / "imcs21"
    dev_json = _ensure_dev_json(args.dev_json, clone_dir, args.repo_url)
    records = json.loads(dev_json.read_text(encoding="utf-8"))
    selected = select_records(
        records, per_disease=args.per_disease, seed=args.seed, prefix=args.prefix
    )
    write_products(selected, args.out)

    diseases = sorted({item["disease"] for item in selected})
    print(
        f"已采样 {len(selected)} 条（{len(diseases)} 疾病 × {args.per_disease}，"
        f"seed={args.seed}）：剧本 {args.out / 'scripts'}，gold {args.out / 'gold'}"
    )


if __name__ == "__main__":
    main()
