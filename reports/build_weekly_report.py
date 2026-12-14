"""Build the weekly reproduction report from results already on disk.

Reads logs and figures only. Does not start or stop training.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
VIZ = ROOT / "smooth220_repro" / "outputs" / "full200" / "viz"
DIAGNOSIS = VIZ / "diagnosis.json"
METRICS = ROOT / "smooth220_repro" / "outputs" / "full200" / "metrics.json"
AXES = ROOT / "trfe" / "data" / "annotations" / "axes.json"
PRETRAIN_HISTORY = ROOT / "trfe" / "outputs" / "pretrain_modelnet" / "history.jsonl"
PRETRAIN_BEST = ROOT / "trfe" / "outputs" / "pretrain_modelnet" / "best.pt"
INFER = ROOT / "trfe" / "outputs" / "pretrain_modelnet" / "infer_best" / "metrics.json"
FINETUNE_HISTORY = ROOT / "trfe" / "outputs" / "finetune_spacecraft" / "history.jsonl"
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")

SHAPE_NAME = {
    "dual_wing": "双翼",
    "single_wing": "单翼",
    "body_axis_only": "仅本体轴",
}
SYMMETRY_NAME = {
    1: "前向和上轴都唯一",
    2: "允许沿轴反向",
    3: "只定义前向",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def vector_text(value) -> str:
    if value is None:
        return "空"
    return "(" + ", ".join(str(int(item) if float(item).is_integer() else item) for item in value) + ")"


def set_run_font(run, east_asia: str = "宋体", size: float = 12, bold: bool = False, color: RGBColor | None = None) -> None:
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Times New Roman"
    if color is not None:
        run.font.color.rgb = color
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.append(r_fonts)
    r_fonts.set(qn("w:ascii"), "Times New Roman")
    r_fonts.set(qn("w:hAnsi"), "Times New Roman")
    r_fonts.set(qn("w:eastAsia"), east_asia)


def style_document(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.2)
    section.right_margin = Cm(2.2)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)
    for style_name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        style = document.styles[style_name]
        style.font.name = "Times New Roman"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")


def add_text(paragraph, text: str, size: float = 12, bold: bool = False, east_asia: str = "宋体", color: RGBColor | None = None) -> None:
    run = paragraph.add_run(text)
    set_run_font(run, east_asia, size, bold, color)


def paragraph(document: Document, text: str = "", size: float = 12, bold: bool = False, center: bool = False, space_after: float = 6, space_before: float = 0) -> None:
    block = document.add_paragraph()
    block.paragraph_format.space_after = Pt(space_after)
    block.paragraph_format.space_before = Pt(space_before)
    block.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    block.paragraph_format.line_spacing = 1.15
    if center:
        block.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if text:
        add_text(block, text, size, bold)
    return block


def bullet(document: Document, text: str) -> None:
    block = document.add_paragraph(style="List Bullet")
    block.clear()
    block.paragraph_format.space_after = Pt(3)
    add_text(block, text, 12)


def shade_cell(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), fill)
    shade.set(qn("w:val"), "clear")
    tc_pr.append(shade)


def set_cell(cell, text: str, bold: bool = False, center: bool = True, fill: str | None = None) -> None:
    cell.text = ""
    block = cell.paragraphs[0]
    block.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    block.paragraph_format.space_after = Pt(0)
    block.paragraph_format.space_before = Pt(0)
    add_text(block, text, 10.5, bold)
    if fill:
        shade_cell(cell, fill)


def add_table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.autofit = True
    for index, header in enumerate(headers):
        set_cell(table.rows[0].cells[index], header, bold=True, fill="1F3A5F")
        for run in table.rows[0].cells[index].paragraphs[0].runs:
            run.font.color.rgb = RGBColor(255, 255, 255)
    for row_index, row in enumerate(rows):
        fill = "F4F7FB" if row_index % 2 == 0 else "FFFFFF"
        for column, value in enumerate(row):
            set_cell(table.rows[row_index + 1].cells[column], value, fill=fill)
    paragraph(document, "", space_after=4)


def add_picture(document: Document, path: Path, caption: str, width_cm: float = 16.2) -> None:
    block = document.add_paragraph()
    block.alignment = WD_ALIGN_PARAGRAPH.CENTER
    block.paragraph_format.space_before = Pt(8)
    block.paragraph_format.space_after = Pt(2)
    block.add_run().add_picture(str(path), width=Cm(width_cm))
    paragraph(document, caption, size=10.5, center=True, space_after=10)


def add_page_number(paragraph_obj) -> None:
    run = paragraph_obj.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(end)
    set_run_font(run, "宋体", 9)


def configure_plot_font() -> None:
    if FONT.exists():
        font_manager.fontManager.addfont(str(FONT))
        plt.rcParams["font.family"] = "Noto Sans CJK SC"
    plt.rcParams["axes.unicode_minus"] = False


def plot_pretrain(history: list[dict], destination: Path) -> dict:
    complete = [row for row in history if not row.get("partial")]
    epochs = [row["epoch"] for row in complete]
    train_loss = [row["train"]["loss"] for row in complete]
    val_loss = [row["val"]["loss"] for row in complete]
    train_acc = [row["train"]["accuracy"] * 100 for row in complete]
    val_acc = [row["val"]["accuracy"] * 100 for row in complete]
    best_index = max(range(len(complete)), key=lambda index: complete[index]["val"]["accuracy"])
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    axes[0].plot(epochs, train_loss, color="#1F4E79", label="训练损失")
    axes[0].plot(epochs, val_loss, color="#C45911", label="验证损失")
    axes[0].set_xlabel("轮次")
    axes[0].set_ylabel("交叉熵")
    axes[0].set_title("ModelNet40 分类损失")
    axes[0].legend()
    axes[1].plot(epochs, train_acc, color="#1F4E79", label="训练准确率")
    axes[1].plot(epochs, val_acc, color="#C45911", label="验证准确率")
    axes[1].axvline(complete[best_index]["epoch"], color="#7F7F7F", linestyle="--", linewidth=1, label=f"完整轮次最高：第 {complete[best_index]['epoch']} 轮")
    axes[1].set_xlabel("轮次")
    axes[1].set_ylabel("准确率（%）")
    axes[1].set_title("ModelNet40 分类准确率")
    axes[1].legend()
    for axis in axes:
        axis.grid(True, linewidth=0.4, alpha=0.5)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return complete[best_index]


def plot_finetune(history: list[dict], destination: Path) -> dict:
    epochs = [row["epoch"] for row in history]
    best_index = min(range(len(history)), key=lambda index: history[index]["val"]["axis_loss"])
    best_epoch = history[best_index]["epoch"]
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.2))
    axes[0].plot(epochs, [row["train"]["forward_deg"] for row in history], color="#1F4E79", label="训练集前向轴")
    axes[0].plot(epochs, [row["val"]["forward_deg"] for row in history], color="#C45911", label="验证集前向轴")
    axes[0].plot(epochs, [row["train"]["up_deg"] for row in history], color="#1F4E79", linestyle="--", label="训练集上轴")
    axes[0].plot(epochs, [row["val"]["up_deg"] for row in history], color="#C45911", linestyle="--", label="验证集上轴")
    axes[0].axvline(best_epoch, color="#7F7F7F", linestyle=":", linewidth=1)
    axes[0].set_xlabel("轮次")
    axes[0].set_ylabel("平均夹角（度）")
    axes[0].set_title("本体轴夹角")
    axes[0].legend(fontsize=8)
    axes[1].plot(epochs, [row["train"]["regression"] for row in history], color="#1F4E79", label="训练回归损失")
    axes[1].plot(epochs, [row["val"]["axis_loss"] for row in history], color="#C45911", label="验证轴损失")
    axes[1].axvline(best_epoch, color="#7F7F7F", linestyle=":", linewidth=1, label=f"验证轴损失最低：第 {best_epoch} 轮")
    axes[1].set_xlabel("轮次")
    axes[1].set_ylabel("损失")
    axes[1].set_title("轴回归损失")
    axes[1].legend(fontsize=8)
    for axis in axes:
        axis.grid(True, linewidth=0.4, alpha=0.5)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return history[best_index]


def finetune_running() -> bool:
    result = subprocess.run(["ps", "-eo", "cmd"], capture_output=True, text=True, check=False)
    return any("python -m trfe.finetune_spacecraft" in line for line in result.stdout.splitlines())


def checkpoint_summary(path: Path) -> dict:
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=False)
    val = saved.get("val") or {}
    return {
        "epoch": saved.get("epoch"),
        "partial": bool(saved.get("partial")),
        "accuracy": val.get("accuracy"),
        "loss": val.get("loss"),
    }


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_font()
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    stamp = now.strftime("%Y年%m月%d日 %H:%M")
    diagnosis = json.loads(DIAGNOSIS.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    annotations = json.loads(AXES.read_text(encoding="utf-8"))
    models = annotations["models"]
    pretrain = load_jsonl(PRETRAIN_HISTORY)
    finetune = load_jsonl(FINETUNE_HISTORY)
    infer = json.loads(INFER.read_text(encoding="utf-8"))
    best_pretrain = plot_pretrain(pretrain, FIGURE_DIR / "pretrain_curves.png")
    best_finetune = plot_finetune(finetune, FIGURE_DIR / "finetune_curves.png")
    saved_best = checkpoint_summary(PRETRAIN_BEST)
    latest = finetune[-1]
    running = finetune_running()

    shape_counts = Counter(record["shape_class"] for record in models)
    symmetry_counts = Counter(int(record["symmetry"]) for record in models)
    split_counts = Counter(record.get("split") for record in models)
    reviewed = sum(bool(record.get("reviewed")) for record in models)
    panel_masks = sum(record.get("panel_mask") is not None for record in models)
    by_id = {record["id"]: record for record in models}

    document = Document()
    style_document(document)
    footer = document.sections[0].footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_text(footer, "非合作航天器位姿估计复现进度    ", 9)
    add_page_number(footer)

    paragraph(document, "非合作航天器无离线先验的位姿估计与神经隐式重建", 18, True, True, 2, 0)
    paragraph(document, "本周复现实验进度", 16, True, True, 8)
    paragraph(document, "Han et al., IEEE Transactions on Aerospace and Electronic Systems", 11, center=True, space_after=0)
    paragraph(document, "Pose Estimation and Neural Implicit Reconstruction Toward Noncooperative Spacecraft Without Offline Prior Information", 11, center=True, space_after=0)
    paragraph(document, "DOI: 10.1109/TAES.2024.3479199", 11, center=True, space_after=8)
    paragraph(document, f"整理时间：{stamp}（北京时间）", 11, center=True, space_after=2)
    paragraph(document, "数据：JUICE / Osiris，smooth220 序列前 200 帧。全序列 601 帧，由约 300 m 平滑螺旋接近到约 81 m。", 11, center=True, space_after=10)

    document.add_heading("1. 明天可以怎么讲", level=1)
    paragraph(document, "建议先用下面四句话说明边界，再按后文的图展开。数字都来自本机已经写出的结果，不把未跑完的步骤说成论文结果。")
    bullet(document, "论文有三块：位姿跟踪、神经隐式重建、目标参考系网络。前两块已经在 smooth220 前 200 帧上跑完。目标参考系网络的官方代码、权重和 PEU-cloud 没有公开，本周是按论文描述在本地训练，还没有接到这条序列上。")
    bullet(document, f"跟踪的平均相对旋转误差是 {fmt(diagnosis['mean_ER_deg'], 2)}°（{fmt(metrics['ER_rad'], 5)} rad）。平均平移相对误差 ET 是 {fmt(metrics['ET'], 3)}。它大，是因为亚度倾斜在约 300 m 的距离上会变成数米的切向位移；首帧距离约 {fmt(diagnosis['first_step']['range_m'], 1)} m，绝对距离没有估错一个数量级。")
    bullet(document, "重建训练到第 500 步时，渲染能看出航天器轮廓。符号距离场没有越过零等值面，所以没有抽出网格。")
    bullet(
        document,
        f"ModelNet40 只训练了形状分类，用来得到编码器。完整轮次的最高验证准确率是第 {best_pretrain['epoch']} 轮的 {fmt(best_pretrain['val']['accuracy'] * 100, 2)}%。"
        f"停训时未完成的第 {saved_best['epoch']} 轮验证到 {fmt((saved_best['accuracy'] or 0) * 100, 2)}%，当前权重用的是这一份。"
        f"航天器本体轴微调{'仍在进行' if running else '已停在'}第 {latest['epoch']} 轮：训练集前向轴 {fmt(latest['train']['forward_deg'], 1)}°，验证集前向轴 {fmt(latest['val']['forward_deg'], 1)}°。验证集从中期以后没有稳定下降，不能说已经泛化到没见过的卫星。",
    )

    document.add_heading("2. 本周做了什么", level=1)
    paragraph(document, "官方实现没有公开。本周在本地把论文的三条链路分别落到了可检查的结果上。跟踪和重建用的是 BundleTrack 与 BundleSDF；目标参考系网络按论文给出的输入、编码器和损失形式自行实现。")
    add_table(
        document,
        ["模块", "本周状态", "可以汇报的结果", "还不能说的话"],
        [
            ["位姿跟踪", "前 200 帧已完成", f"199 步，ER {fmt(diagnosis['mean_ER_deg'], 2)}°，ET {fmt(metrics['ET'], 2)}", "还没有跑完全序列 601 帧"],
            ["神经隐式重建", "已训练，无网格", "第 500 步渲染可见轮廓", "没有网格，也不能把它当成论文里的完整重建"],
            ["数据与标注", "已完成", f"{reviewed} 架已复核，划分 70/20/10", "帆板掩码还没有标，第一轮微调不做帆板转动"],
            ["ModelNet40 预训练", "已停止", f"验证分类 {fmt((saved_best['accuracy'] or 0) * 100, 2)}%", "这是日常物体分类，不是卫星本体轴精度"],
            ["航天器轴微调", "进行中" if running else "已中断", f"写到第 {latest['epoch']}/100 轮", "还没有在 JUICE 重建点云上估计本体轴"],
            ["接到跟踪结果", "未开始", "无", "不能报告目标参考系角误差"],
        ],
    )

    document.add_heading("3. 位姿跟踪：前 200 帧", level=1)
    paragraph(document, "评价指标沿用相对运动。设相邻两帧位姿为 Ti、Tj，比较的是 Tj 乘以 Ti 的逆，因此一个固定的本体坐标系会在相对误差里消掉。目标参考系网络以后即使接上，也不会靠它把 ER 和 ET 变小。它改变的是绝对机体系的轴向。")
    add_table(
        document,
        ["指标", "数值", "含义"],
        [
            ["帧数", "200（199 个帧间步）", "smooth220 的开头一段，不是全序列"],
            ["ER", f"{fmt(metrics['ER_rad'], 5)} rad，{fmt(diagnosis['mean_ER_deg'], 2)}°", "相邻帧相对旋转的平均误差"],
            ["ET", fmt(metrics["ET"], 3), "平移误差除以真实平移长度，无量纲"],
            ["EP", fmt(metrics["EP"], 3), "mean(ER 的弧度) + mean(ET)"],
            ["尺度", f"{fmt(metrics['meters_per_unit'], 2)} m / 跟踪单位", "深度图按这个比例换回米"],
            ["首帧距离", f"{fmt(diagnosis['first_step']['range_m'], 1)} m", "与序列起点约 300 m 一致"],
            ["关键帧", "、".join(diagnosis["keyframes"]), "新关键帧需与已有关键帧至少相差 5°"],
        ],
    )
    add_picture(
        document,
        VIZ / "01_inputs" / "000000.png",
        "图 1  第 0 帧输入。原图 1024×1024，目标掩码约 174×55 像素；缩到 LoFTR 使用的 400 像素后，目标只剩约 68×21 像素。深度约 295.8–296.9 m，目标自身的深度起伏大约 1 m。",
    )
    add_picture(
        document,
        VIZ / "02_loftr" / "000001_match_000000_before_ransac.png",
        "图 2  第 1 帧与第 0 帧在 RANSAC 之前的 LoFTR 匹配，共 290 个匹配，中位位移 0 像素。开头两帧运动很小，匹配落在目标本体和两侧帆板上。",
    )
    add_picture(
        document,
        VIZ / "04_pose_graph" / "keyframes.png",
        "图 3  200 帧里选出 6 个关键帧：0、129、150、168、182、194。新关键帧要和每一个已有关键帧至少相差 5°。",
    )
    add_picture(
        document,
        VIZ / "05_pose" / "relative_errors.png",
        "图 4  相邻帧相对误差。上图旋转误差大部分在 1° 以内，个别步到约 1.8°。下图 ET 在前 120 帧起伏大，之后降到较低水平。",
    )
    add_picture(
        document,
        VIZ / "05_pose" / "translation_lever_arm.png",
        "图 5  平移误差的来源。绿线是真实帧间平移，大约零点几米到两米。蓝线和橙线是估计平移及其与真值之差，和紫线（旋转误差乘以距离）几乎重合。首步旋转误差 0.138°，距离 296.2 m，对应切向位移约 0.72 m，而这一步真实平移只有 0.47 m，所以 ET 会到 1.55。",
    )
    paragraph(document, "汇报时如果被问到“平移是不是失败了”，可以指着图 5 说：估计出的平移长度主要由那个很小的角度误差乘以距离决定，真实平移比这个杠杆臂短，比值 ET 就被放大了。")

    document.add_heading("4. 神经隐式重建", level=1)
    paragraph(document, "重建从第 129 帧这个关键帧之后的记忆点云开始。场训练了 500 步。渲染里能看到两侧帆板和中间本体的轮廓，说明观测和位姿已经能支撑一个粗外形。符号距离场的取值范围没有跨过 0，等值面提不出网格，所以本周没有三维网格结果。图 7 是膨胀八叉树点，不是表面。")
    add_picture(
        document,
        VIZ / "06_nerf" / "image_step_0000500.png",
        "图 6  神经场第 500 步的渲染。能看出航天器剪影，细节还没有分离成可测量的表面。",
    )
    add_picture(
        document,
        VIZ / "06_nerf" / "geometry.png",
        "图 7  重建过程中的膨胀八叉树点。点很稀，不能把它展示成已经重建出的网格。",
    )

    document.add_heading("5. 目标参考系网络的数据", level=1)
    paragraph(document, "论文把训练分成两段。第一段在对齐过的 ModelNet40 上做 40 类形状分类，只为了让编码器先学会局部几何；分类头在第二段丢掉。第二段才在带本体轴标注的航天器点云上学习“载荷方向是前向，太阳帆板方向是上轴”。JUICE 本身不在这 100 架里面，也没有事先给出它的点云。以后要用的是在线重建出来的点云。")
    paragraph(document, f"对齐 ModelNet40 使用官方测试划分：训练样本在每个轮次里是 9843 个形状各随机旋转 100 次，验证集是 2468 个测试形状各旋转 1 次，合计 12311 个形状。每个云采样 2048 个点，含坐标和法向。NASA 三维模型库中保留 100 架航天器，每架采样 4000 点，去掉质心并缩放到单位半径，保留文件原来的朝向，没有用主成分分析冒充本体坐标系。火箭、载人飞船和空间站没有当作卫星来标注。")
    paragraph(document, f"100 架全部人工复核（{reviewed}/100）。按模型而不是按旋转样本划分，种子 2025，训练 {split_counts['train']}、测试 {split_counts['test']}、验证 {split_counts['val']}。这样同一架航天器不会同时出现在训练和测试里。帆板点掩码目前有 {panel_masks} 架，所以正在跑的微调没有做帆板转动和帆板裁剪，只用了噪声、平移、各向异性缩放和随机丢点。")
    add_table(
        document,
        ["外形类", "架数", "含义"],
        [
            ["双翼 dual_wing", str(shape_counts["dual_wing"]), "两侧都有帆板，前向和帆板轴都回归"],
            ["单翼 single_wing", str(shape_counts["single_wing"]), "只有一侧帆板"],
            ["仅本体轴 body_axis_only", str(shape_counts["body_axis_only"]), "用本体上的载荷轴或结构轴，不把帆板当主轴"],
        ],
    )
    add_table(
        document,
        ["对称类型", "架数", "损失怎么用"],
        [
            ["1", str(symmetry_counts[1]), "前向和上轴反向都不算对"],
            ["2", str(symmetry_counts[2]), "允许的反向里取角度和最小的一种"],
            ["3", str(symmetry_counts.get(3, 0)), "只约束前向；这 100 架里没有这一类"],
        ],
    )
    examples = []
    for model_id in ("000", "002", "019"):
        record = by_id[model_id]
        examples.append([
            record["id"],
            record["name"],
            SHAPE_NAME.get(record["shape_class"], record["shape_class"]),
            SYMMETRY_NAME[int(record["symmetry"])],
            vector_text(record["forward"]),
            vector_text(record["up"]),
            {"train": "训练", "val": "验证", "test": "测试"}.get(record["split"], str(record["split"])),
        ])
    add_table(document, ["编号", "名称", "外形", "对称", "前向", "上轴", "划分"], examples)
    paragraph(document, "表中的前向和上轴是人工写进标注文件的本体方向。下面预览图里的红、绿、蓝箭头是点云文件的 +X、+Y、+Z，不是这组本体轴。颜色表示文件坐标系里的高度，不是部件类别。", size=10.5)
    add_picture(
        document,
        ROOT / "trfe" / "data" / "annotations" / "previews" / "000.png",
        "图 8  000 号 AcrimSAT 的采样预览，4000 点。标注为双翼、对称类型 2，前向 (0, -1, 0)，上轴 (-1, 0, 0)，允许上轴反向，划入训练集。",
    )

    document.add_heading("6. ModelNet40 预训练", level=1)
    paragraph(document, "这一段只做 40 类分类。每个训练形状每个轮次在线旋转 100 次，并加噪声、平移、各向异性缩放和最高 87.5% 的丢点。学习率 0.001，权重衰减 0.0001，Adam。论文批大小是 512；16 GB 显存放不下 2048 点的两两距离，本地用 16。计划 400 轮。没有按验证损失提前停止，验证只负责更新 best.pt。")
    complete_pretrain = [row for row in pretrain if not row.get("partial")]
    last_complete = complete_pretrain[-1]
    partial_rows = [row for row in pretrain if row.get("partial")]
    partial_row = partial_rows[-1] if partial_rows else None
    partial_sentence = ""
    if partial_row is not None:
        higher = partial_row["val"]["accuracy"] > best_pretrain["val"]["accuracy"]
        reason = "高于此前任何一个完整轮次，所以被写进了 best.pt。" if higher else "没有超过完整轮次的最高准确率。"
        partial_sentence = (
            f"第 {partial_row['epoch']} 轮只训练了 {partial_row['train']['steps']}/{last_complete['train']['steps']} 步就停止，"
            f"这一次验证准确率是 {fmt(partial_row['val']['accuracy'] * 100, 2)}%，{reason}"
            "它不是完整的一轮。"
        )
    paragraph(
        document,
        f"历史文件里最后一条完整记录是第 {last_complete['epoch']} 轮，验证准确率 {fmt(last_complete['val']['accuracy'] * 100, 2)}%。"
        f"完整轮次里验证准确率最高的是第 {best_pretrain['epoch']} 轮，{fmt(best_pretrain['val']['accuracy'] * 100, 2)}%（验证损失 {fmt(best_pretrain['val']['loss'], 3)}）。"
        f"{partial_sentence}微调默认读取的就是这份 best.pt。",
    )
    paragraph(document, f"第 {infer['epoch']} 轮权重曾在官方测试集上单独复测：{infer['correct']}/{infer['samples']} = {fmt(infer['inference_accuracy'] * 100, 2)}%，协议是每个测试形状一次随机旋转、不做几何增强、关闭 dropout。当时记录的验证准确率是 {fmt(infer['recorded_validation_accuracy'] * 100, 2)}%。图 10 和图 11 属于这次复测，不是对当前 best.pt 的重新测试。")
    add_picture(document, FIGURE_DIR / "pretrain_curves.png", "图 9  ModelNet40 预训练曲线，只含历史文件里的完整轮次。虚线是这些完整轮次中验证准确率最高的一轮。")
    add_picture(document, ROOT / "trfe" / "outputs" / "pretrain_modelnet" / "infer_best" / "per_class_accuracy.png", "图 10  第 14 轮检查点在 ModelNet40 官方测试集上的各类准确率。飞机、窗帘、吉他、键盘、笔记本电脑和 person 为 100%。花盆、衣柜、床头柜明显更低，家具类之间容易混淆。")
    add_picture(document, ROOT / "trfe" / "outputs" / "pretrain_modelnet" / "infer_best" / "mistakes.png", "图 11  第 14 轮检查点置信度最高的错例。花盆被分成花瓶、长凳被分成沙发、书桌被分成桌子，输入是旋转后的点云。")
    paragraph(document, "这部分对老师需要讲清楚的是：86% 左右只说明编码器能区分常见物体。40 类分类头在微调时整头丢弃，不代表卫星前向轴有 86% 的准确率。")

    document.add_heading("7. 航天器本体轴微调（进行中）" if running else "7. 航天器本体轴微调", level=1)
    status = "进程仍在运行，下面的数字会继续变化。" if running else "整理文档时进程已经不在。下面是历史文件里的最后一轮。"
    paragraph(document, f"截至 {stamp}，历史文件写到第 {latest['epoch']}/100 轮。{status}每轮使用 70 架训练星各 2000 次在线随机旋转，共 140000 个样本，批大小 16。验证是 10 架、每架一个新的随机姿态，没有几何增强。测试集 20 架要等 100 轮全部结束后才评估一次，现在没有测试数字。")
    paragraph(document, "网络从预训练编码器继续训练，不冻结。新建 3 类分类头，并为双翼、单翼、仅本体轴各建一个方向回归头。样本只进入自己那一类的回归头。总损失是分类交叉熵加上对称感知的轴回归损失。best.pt 只在验证轴损失下降时更新。")
    selected_rows = []
    for row in (finetune[0], best_finetune, latest):
        if row["epoch"] not in {item["epoch"] for item in selected_rows}:
            selected_rows.append(row)
    add_table(
        document,
        ["轮次", "训练前向角", "训练上轴角", "验证轴损失", "验证分类", "验证前向角", "验证上轴角"],
        [
            [
                str(row["epoch"]),
                f"{fmt(row['train']['forward_deg'], 1)}°",
                f"{fmt(row['train']['up_deg'], 1)}°",
                fmt(row["val"]["axis_loss"], 2),
                f"{int(round(row['val']['accuracy'] * row['val']['samples']))}/{row['val']['samples']}",
                f"{fmt(row['val']['forward_deg'], 1)}°",
                f"{fmt(row['val']['up_deg'], 1)}°",
            ]
            for row in selected_rows
        ],
    )
    paragraph(document, f"表中是第 1 轮、验证轴损失最低的第 {best_finetune['epoch']} 轮，以及目前最后一轮；相同轮次只保留一行。验证分类的分母是 10 架，所以 0.8 和 0.9 只差一架。")
    add_picture(
        document,
        FIGURE_DIR / "finetune_curves.png",
        f"图 12  微调曲线。实线是前向轴，虚线是上轴。点线标出验证轴损失最低的第 {best_finetune['epoch']} 轮。训练角持续下降；验证角在大约 40° 到 80° 之间跳动，因为每轮只给 10 架各抽一个姿态。",
    )
    paragraph(document, f"第 {latest['epoch']} 轮训练集前向轴 {fmt(latest['train']['forward_deg'], 1)}°、上轴 {fmt(latest['train']['up_deg'], 1)}°，说明 70 架见过的卫星正在被拟合。验证前向轴仍是 {fmt(latest['val']['forward_deg'], 1)}°。随机两个方向的平均夹角是 90°，所以验证集还远没有对齐。分类准确率维持在 8/10 或 9/10，只能说明三种外形大体能分开。")
    paragraph(document, "因此现在适合汇报的说法是：微调已经开始，训练星的轴误差明显小于随机；没见过的 10 架还不稳定。不要把训练角 14° 左右说成对 JUICE 的本体轴精度。")

    document.add_heading("8. 还没有做", level=1)
    bullet(document, "用微调后的网络读取 smooth220 重建点云，输出本体坐标系，并和数据集真值比较轴向角。这是目标参考系模块真正对应论文实验的一步。")
    bullet(document, "补帆板掩码，再做帆板转动和裁剪增强。")
    bullet(document, "让符号距离场跨过零等值面，抽出网格；当前 500 步没有做到。")
    bullet(document, "把前 200 帧扩展到 smooth220 全序列 601 帧，并和论文表格里的场景逐项对照。官方代码未公开，论文也没有给出注意力头数、邻域大小和分类损失与回归损失的混合权重，本地取值不能直接称为复现了论文数字。")

    document.add_heading("9. 本地实现里论文没有写死的选择", level=1)
    paragraph(document, "这些选择都写进了检查点，汇报时如果被问到“是不是论文原设置”，按这张表回答。")
    add_table(
        document,
        ["项目", "论文", "本地"],
        [
            ["预训练批大小", "512", "16"],
            ["邻域 K、局部宽度、全局宽度", "未给出", "32、128、1024"],
            ["注意力", "四层，无位置编码", "单头，无残差"],
            ["分类与回归的损失权重", "未给出", "两者直接相加"],
            ["预训练轮数", "400", f"停在第 {saved_best['epoch']} 轮" + ("，该轮未完成" if saved_best["partial"] else "")],
            ["微调轮数", "100", "按 100 轮在跑"],
            ["数据划分", "按模型 7:2:1", "70/20/10，种子 2025"],
            ["本体轴来源", "人工标注", "100 架本地标注，不用主成分分析"],
        ],
    )

    document.add_heading("10. 图和原始结果在哪里", level=1)
    add_table(
        document,
        ["内容", "位置"],
        [
            ["跟踪与重建可视化", "smooth220_repro/outputs/full200/viz/index.html"],
            ["跟踪指标", "smooth220_repro/outputs/full200/metrics.json"],
            ["标注", "trfe/data/annotations/axes.json"],
            ["预训练曲线数据", "trfe/outputs/pretrain_modelnet/history.jsonl"],
            ["预训练当前权重", "trfe/outputs/pretrain_modelnet/best.pt"],
            ["第 14 轮复测图", "trfe/outputs/pretrain_modelnet/infer_best/"],
            ["微调曲线数据", "trfe/outputs/finetune_spacecraft/history.jsonl"],
            ["本报告的新曲线", "reports/figures/"],
        ],
    )
    paragraph(document, "微调还在写历史文件。汇报前如果需要把第 7 节更新到最新一轮，在项目根目录执行：source smooth220_repro/env.sh && python reports/build_weekly_report.py。这个命令只读结果、重新生成文档，不会启动或停止训练。")

    output = REPORT_DIR / "非合作航天器位姿估计复现进度_20261209.docx"
    document.save(output)
    print(output)
    print(f"finetune_epoch {latest['epoch']} running {running}")
    print(f"pretrain_best epoch {saved_best['epoch']} partial {saved_best['partial']} acc {saved_best['accuracy']}")


if __name__ == "__main__":
    main()
