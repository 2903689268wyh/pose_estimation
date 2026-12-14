"""Create and check the spacecraft axis annotations used for fine-tuning.

The sampled NASA clouds keep the mesh-file orientation. Filling this file is a
manual semantic decision: payload forward, solar-array up, and a symmetry type.
Principal axes are not accepted as a substitute.

    python -m trfe.prepare_finetune_annotations
    python -m trfe.prepare_finetune_annotations --validate
    python -m trfe.prepare_finetune_annotations --assign-splits
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "processed" / "nasa100" / "manifest.json"
ANNOTATION_ROOT = ROOT / "data" / "annotations"
TEMPLATE = ANNOTATION_ROOT / "axes.json"
PREVIEWS = ANNOTATION_ROOT / "previews"

INSTRUCTIONS = {
    "frame": "预览图里的红、绿、蓝箭头是点云文件坐标系的 +X、+Y、+Z。标注向量写在这个坐标系里。去质心和单位化不改变方向。",
    "blender": "不要把 Blender 默认导入 glTF 后的世界坐标直接填进来。Blender 会绕 X 轴把 glTF 转成 Z-up。若必须从 Blender 世界坐标换算：文件 x=Blender x，文件 y=-Blender z，文件 z=Blender y。",
    "forward": "载荷、望远镜或主发动机的指向，写成三点数组，不必单位化。",
    "up": "太阳帆板轴。与 forward 不能接近平行。对称类型 3 可以留空。",
    "shape_class": "外观和主轴定义方式相同的型号用同一个字符串，微调时每一类有自己的回归头。类别名称由标注决定，文献图 6 没有给出可直接抄用的名单。",
    "symmetry": {
        "1": "前向和向上都唯一，反向不算正确机体轴。两个翻转开关都保持 false。",
        "2": "前向、向上，或两者同时反向后仍是可接受的机体轴。至少打开一个翻转开关。损失取这些候选里的最小角度。",
        "3": "只有前向有定义，向上可以绕前向转动。up 留空。损失只要求预测的向上与真实前向垂直。",
    },
    "split": "100 个模型全部标完后运行 --assign-splits。按模型分成 70 训练、20 测试、10 验证，对应文献的 7:2:1。不要按旋转样本划分。",
    "panels": "帆板转动和帆板裁剪需要额外的布尔掩码，长度 4000，与对应 npz 的点序一致，true 表示帆板点。没有掩码时，微调仍可使用噪声、平移、缩放和随机丢点。",
}


def cloud_path(model: dict) -> Path:
    destination = ROOT / "data" / "processed" / "nasa100"
    matches = sorted(destination.glob(f"{model['id']}_*.npz"))
    if len(matches) != 1:
        raise FileNotFoundError(f"{model['id']} matched {len(matches)} clouds")
    return matches[0]


def empty_record(model: dict) -> dict:
    path = cloud_path(model)
    return {
        "id": model["id"],
        "name": model["name"],
        "cloud": str(path.relative_to(ROOT.parent)),
        "source_mesh": model["source"],
        "preview": str((PREVIEWS / f"{model['id']}.png").relative_to(ROOT.parent)),
        "shape_class": None,
        "symmetry": None,
        "forward": None,
        "up": None,
        "allow_forward_flip": False,
        "allow_up_flip": False,
        "panel_hinge_axis": None,
        "panel_mask": None,
        "split": None,
        "reviewed": False,
        "notes": "",
    }


def write_template() -> dict:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    document = {
        "instructions": INSTRUCTIONS,
        "convention": {"x": "payload or telescope forward", "y": "solar-array axis", "z": "right hand, computed"},
        "split_rule": {"train": 70, "test": 20, "val": 10, "seed": 2025, "unit": "model"},
        "models": [empty_record(model) for model in manifest["models"]],
    }
    ANNOTATION_ROOT.mkdir(parents=True, exist_ok=True)
    if not TEMPLATE.exists():
        TEMPLATE.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))


def render_preview(record: dict) -> None:
    destination = ROOT.parent / record["preview"]
    if destination.exists():
        return
    with np.load(ROOT.parent / record["cloud"]) as saved:
        points = saved["points"][:, :3]
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(11, 8))
    axes = [
        figure.add_subplot(2, 2, 1, projection="3d"),
        figure.add_subplot(2, 2, 2),
        figure.add_subplot(2, 2, 3),
        figure.add_subplot(2, 2, 4),
    ]
    color = points[:, 2]
    axes[0].scatter(points[:, 0], points[:, 1], points[:, 2], c=color, s=1, cmap="viridis")
    for axis, name in enumerate("XYZ"):
        color_name = ("r", "g", "b")[axis]
        end = np.zeros(3)
        end[axis] = 0.8
        axes[0].plot([0, end[0]], [0, end[1]], [0, end[2]], color=color_name, lw=2)
        axes[0].text(*end, name, color=color_name)
    center = (points.min(0) + points.max(0)) / 2
    radius = float((points.max(0) - points.min(0)).max()) / 2 + 0.05
    axes[0].set_xlim(center[0] - radius, center[0] + radius)
    axes[0].set_ylim(center[1] - radius, center[1] + radius)
    axes[0].set_zlim(center[2] - radius, center[2] + radius)
    axes[0].set_title("file frame")
    projections = ((0, 1, "X horizontal, Y vertical"), (0, 2, "X horizontal, Z vertical"), (1, 2, "Y horizontal, Z vertical"))
    colors = ("r", "g", "b")
    for axis, (horizontal, vertical, title) in zip(axes[1:], projections):
        axis.scatter(points[:, horizontal], points[:, vertical], c=color, s=1, cmap="viridis")
        axis.plot([0, 0.8], [0, 0], color=colors[horizontal], lw=2)
        axis.plot([0, 0], [0, 0.8], color=colors[vertical], lw=2)
        axis.text(0.84, 0, "XYZ"[horizontal], color=colors[horizontal])
        axis.text(0, 0.84, "XYZ"[vertical], color=colors[vertical])
        axis.set_aspect("equal")
        axis.set_title(title)
        axis.set_xlim(-1.05, 1.05)
        axis.set_ylim(-1.05, 1.05)
    figure.suptitle(f"{record['id']} {record['name']}")
    figure.tight_layout()
    figure.savefig(destination, dpi=120)
    plt.close(figure)


def vector(value, name: str, problems: list[str]) -> np.ndarray | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) != 3:
        problems.append(f"{name} must be a 3-vector or null")
        return None
    array = np.asarray(value, dtype=np.float64)
    if not np.isfinite(array).all() or float(np.linalg.norm(array)) < 1e-6:
        problems.append(f"{name} must be finite and nonzero")
        return None
    return array


def validate(document: dict) -> list[str]:
    problems = []
    models = document.get("models", [])
    if len(models) != 100:
        problems.append(f"expected 100 models, found {len(models)}")
    seen_ids = set()
    for record in models:
        name = f"{record.get('id')} {record.get('name')}"
        if record.get("id") in seen_ids:
            problems.append(f"{name}: duplicate id")
        seen_ids.add(record.get("id"))
        if not record.get("reviewed"):
            problems.append(f"{name}: reviewed is false")
            continue
        shape = record.get("shape_class")
        if not isinstance(shape, str) or not shape.strip():
            problems.append(f"{name}: shape_class is empty")
        symmetry = record.get("symmetry")
        if symmetry not in (1, 2, 3):
            problems.append(f"{name}: symmetry must be 1, 2, or 3")
            continue
        forward = vector(record.get("forward"), f"{name} forward", problems)
        up = vector(record.get("up"), f"{name} up", problems)
        if forward is None:
            problems.append(f"{name}: forward is required")
        if symmetry == 3 and up is not None:
            problems.append(f"{name}: symmetry 3 leaves up empty")
        if symmetry != 3 and up is None:
            problems.append(f"{name}: up is required")
        if forward is not None and up is not None:
            cosine = abs(float(np.dot(forward, up) / (np.linalg.norm(forward) * np.linalg.norm(up))))
            if cosine > 0.95:
                problems.append(f"{name}: forward and up are nearly parallel")
        forward_flip = bool(record.get("allow_forward_flip"))
        up_flip = bool(record.get("allow_up_flip"))
        if symmetry == 1 and (forward_flip or up_flip):
            problems.append(f"{name}: symmetry 1 does not allow flips")
        if symmetry == 2 and not (forward_flip or up_flip):
            problems.append(f"{name}: symmetry 2 needs a flip")
        if symmetry == 3 and (forward_flip or up_flip):
            problems.append(f"{name}: symmetry 3 does not use flip switches")
        if record.get("split") not in (None, "train", "test", "val"):
            problems.append(f"{name}: split must be train, test, val, or null")
        mask = record.get("panel_mask")
        if mask:
            mask_path = ROOT.parent / mask
            if not mask_path.is_file():
                problems.append(f"{name}: panel mask does not exist")
            else:
                values = np.load(mask_path)
                if values.shape != (4000,) or not np.issubdtype(values.dtype, np.bool_):
                    problems.append(f"{name}: panel mask must be a boolean array of length 4000")
    return problems


def assign_splits(document: dict) -> None:
    problems = [item for item in validate(document) if "split must be" not in item and "panel mask" not in item]
    incomplete = [item for item in problems if "reviewed is false" in item or "shape_class" in item or "symmetry" in item or "forward" in item or "up" in item]
    if incomplete:
        raise SystemExit("Finish the axis labels before assigning splits.\n" + "\n".join(incomplete[:20]))
    rule = document["split_rule"]
    order = np.random.default_rng(rule["seed"]).permutation(len(document["models"]))
    names = (["train"] * rule["train"]) + (["test"] * rule["test"]) + (["val"] * rule["val"])
    if len(names) != len(document["models"]):
        raise SystemExit("Split counts do not add up to the model count.")
    for index, split in zip(order, names):
        document["models"][int(index)]["split"] = split
    TEMPLATE.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--assign-splits", action="store_true")
    parser.add_argument("--skip-previews", action="store_true")
    args = parser.parse_args()
    document = write_template()
    if args.assign_splits:
        assign_splits(document)
        print(f"splits written to {TEMPLATE}")
        return
    if not args.skip_previews and not args.validate:
        for index, record in enumerate(document["models"], start=1):
            render_preview(record)
            if index % 10 == 0 or index == len(document["models"]):
                print(f"previews {index}/{len(document['models'])}", flush=True)
    problems = validate(document)
    errors = [item for item in problems if not item.endswith("reviewed is false")]
    unreviewed = len(problems) - len(errors)
    print(f"template {TEMPLATE}")
    print(f"reviewed {100 - unreviewed}/100")
    if errors:
        print("\n".join(errors))
    if args.validate and (errors or unreviewed):
        if unreviewed:
            print(f"unreviewed {unreviewed}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
