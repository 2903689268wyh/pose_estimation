"""Window for inspecting the 100 spacecraft clouds and editing axes.json.

    source smooth220_repro/env.sh
    python -m trfe.annotate_gui
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
from matplotlib import font_manager

matplotlib.use("TkAgg")
_cjk_font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
if _cjk_font.is_file():
    font_manager.fontManager.addfont(str(_cjk_font))
    matplotlib.rcParams["font.family"] = "Noto Sans CJK SC"
matplotlib.rcParams["axes.unicode_minus"] = False
import numpy as np
import tkinter as tk
import tkinter.font as tkfont
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
ANNOTATION = ROOT / "data" / "annotations" / "axes.json"
DIRECTIONS = {
    "+X": (1, 0, 0),
    "-X": (-1, 0, 0),
    "+Y": (0, 1, 0),
    "-Y": (0, -1, 0),
    "+Z": (0, 0, 1),
    "-Z": (0, 0, -1),
}
DIRECTION_COLOR = {
    "+X": ("#c0392b", "#ffffff"),
    "-X": ("#f5b7b1", "#1a1a1a"),
    "+Y": ("#196f3d", "#ffffff"),
    "-Y": ("#abebc6", "#1a1a1a"),
    "+Z": ("#1a5276", "#ffffff"),
    "-Z": ("#aed6f1", "#1a1a1a"),
}
SHAPE_PRESETS = (
    ("dual_wing", "左右都有帆板"),
    ("single_wing", "只有一侧帆板"),
    ("body_axis_only", "看不清帆板"),
)


def ui_font(size: int, weight: str = "normal") -> tuple[str, int, str]:
    families = set(tkfont.families())
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "Source Han Sans SC", "Droid Sans Fallback", "song ti", "fangsong ti"):
        if name in families:
            return (name, size, weight)
    return ("TkDefaultFont", size, weight)


def as_vector(value) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    vector = [float(item) for item in value]
    if not np.isfinite(vector).all() or float(np.linalg.norm(vector)) < 1e-6:
        return None
    return vector


class Annotator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.font = ui_font(20)
        self.title_font = ui_font(24, "bold")
        self.step_font = ui_font(20, "bold")
        self.hint_font = ui_font(18)
        self.document = json.loads(ANNOTATION.read_text(encoding="utf-8"))
        self.records = self.document["models"]
        self.index = 0
        self.loading = False
        self.dirty = False
        self.only_open = tk.BooleanVar(value=False)
        self.zoom = 1.0
        self.base_radius = 1.0
        self.view_center = np.zeros(3)
        self.scatter = None
        self.shown_step = 0
        self.long_axis = None
        self.title("航天器机体轴标注")
        self.geometry("1480x920")
        self.minsize(1180, 760)
        self._style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.bind("<Left>", self._key_prev)
        self.bind("<Right>", self._key_next)
        self.bind_all("<Control-s>", self._save_key)
        self._show(0)

    def _style(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure(".", font=self.font)
        style.configure("TLabel", font=self.font)
        style.configure("TButton", font=self.font, padding=(12, 8))
        style.configure("TCheckbutton", font=self.font)
        style.configure("TRadiobutton", font=self.font)
        style.configure("TCombobox", font=self.font)
        style.configure("TLabelframe", padding=12)
        style.configure("TLabelframe.Label", font=self.step_font)
        style.layout("Current.TLabelframe", style.layout("TLabelframe"))
        style.configure("Current.TLabelframe", padding=12)
        style.configure("Current.TLabelframe.Label", font=self.step_font, foreground="#9a3412")
        style.configure("Treeview", font=self.font, rowheight=32)
        self.option_add("*TCombobox*Listbox.font", self.font)
        self.option_add("*Listbox.font", self.font)

    def _build(self) -> None:
        pane = ttk.Panedwindow(self, orient="horizontal")
        pane.pack(fill="both", expand=True)
        left = ttk.Frame(pane)
        right = ttk.Frame(pane)
        pane.add(left, weight=3)
        pane.add(right, weight=2)

        self.figure = Figure(figsize=(6.5, 6.5), dpi=100)
        self.axes = self.figure.add_subplot(111, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.figure, master=left)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        view_bar = ttk.Frame(left)
        view_bar.pack(fill="x", padx=10, pady=(6, 0))
        ttk.Button(view_bar, text="放大", command=lambda: self._change_zoom(1.25)).pack(side="left")
        ttk.Button(view_bar, text="缩小", command=lambda: self._change_zoom(0.8)).pack(side="left", padx=8)
        ttk.Button(view_bar, text="复位视角", command=self._reset_zoom).pack(side="left")
        self.view_hint = ttk.Label(
            left,
            text="左键拖动旋转，滚轮缩放。红线 +X，绿线 +Y，蓝线 +Z。点的黄紫只表示高低。橙色“前”是载荷指向的那一头，紫色“上”是帆板展开的轴。",
            font=self.hint_font,
            wraplength=760,
        )
        self.view_hint.pack(fill="x", padx=10, pady=6)
        left.bind("<Configure>", lambda event: self.view_hint.configure(wraplength=max(320, event.width - 24)))

        header = ttk.Frame(right)
        header.pack(fill="x", padx=12, pady=(10, 4))
        self.heading = ttk.Label(header, text="", font=self.title_font, wraplength=560)
        self.heading.pack(anchor="w")
        self.progress = ttk.Label(header, text="", font=self.hint_font)
        self.progress.pack(anchor="w", pady=(2, 0))

        self.guide = tk.Label(
            right,
            text="",
            font=self.hint_font,
            bg="#fff4d6",
            fg="#1a1a1a",
            justify="left",
            anchor="w",
            wraplength=540,
            padx=14,
            pady=12,
        )
        self.guide.pack(fill="x", padx=12, pady=(6, 2))
        self.axis_check = tk.Label(
            right,
            text="",
            font=self.hint_font,
            bg="#e8f1fb",
            fg="#1a1a1a",
            justify="left",
            anchor="w",
            wraplength=540,
            padx=14,
            pady=12,
        )
        self.axis_check.pack(fill="x", padx=12, pady=(2, 6))

        tools = ttk.Frame(right)
        tools.pack(fill="x", padx=12, pady=(0, 4))
        ttk.Checkbutton(tools, text="只看还没复核的", variable=self.only_open, command=self._fill_list).pack(side="left")
        ttk.Button(tools, text="下一个未复核", command=self._next_open).pack(side="right")

        self.model_list = tk.Listbox(
            right,
            font=self.font,
            height=5,
            exportselection=False,
            activestyle="dotbox",
        )
        self.model_list.pack(fill="x", padx=12, pady=(0, 6))
        self.model_list.bind("<<ListboxSelect>>", self._select_list)

        scroller = ttk.Frame(right)
        scroller.pack(fill="both", expand=True, padx=8)
        self.form_canvas = tk.Canvas(scroller, highlightthickness=0, borderwidth=0)
        form_scroll = ttk.Scrollbar(scroller, orient="vertical", command=self.form_canvas.yview)
        self.form_inner = ttk.Frame(self.form_canvas)
        self.form_window = self.form_canvas.create_window((0, 0), window=self.form_inner, anchor="nw")
        self.form_inner.bind("<Configure>", self._form_resized)
        self.form_canvas.bind("<Configure>", self._form_canvas_resized)
        self.form_canvas.configure(yscrollcommand=form_scroll.set)
        self.form_canvas.pack(side="left", fill="both", expand=True)
        form_scroll.pack(side="right", fill="y")

        self.step_frames = []
        self.step_titles = [
            "第 1 步    先分清载荷和帆板",
            "第 2 步    帆板有几侧",
            "第 3 步    载荷朝哪一头",
            "第 4 步    帆板沿哪根轴",
            "第 5 步    反方向还算不算对",
            "第 6 步    复核并保存",
        ]
        self._build_steps()
        self._bind_form_scroll(self.form_inner)

        actions = ttk.Frame(right)
        actions.pack(fill="x", padx=12, pady=8)
        ttk.Button(actions, text="上一个", command=self._prev).pack(side="left")
        ttk.Button(actions, text="保存", command=self._save).pack(side="left", padx=8)
        ttk.Button(actions, text="下一个", command=self._next).pack(side="left")
        self.status = ttk.Label(right, text="", font=self.hint_font, wraplength=560)
        self.status.pack(fill="x", padx=12, pady=(0, 10))
        right.bind("<Configure>", self._right_resized)

        for variable in (self.symmetry, self.forward_flip, self.up_flip, self.reviewed, *self.forward_vars, *self.up_vars):
            variable.trace_add("write", self._mark_dirty)
        self.shape_class.bind("<<ComboboxSelected>>", self._mark_dirty)
        self.shape_class.bind("<KeyRelease>", self._mark_dirty)
        self.notes.bind("<KeyRelease>", self._mark_dirty)

    def _build_steps(self) -> None:
        parent = self.form_inner
        look = self._step(parent, 0)
        ttk.Label(
            look,
            font=self.hint_font,
            wraplength=500,
            text=(
                "转一圈，只找两样东西。第一样是载荷：望远镜口、天线、相机或发动机喷口，它指向的那一头叫前向。"
                "第二样是太阳帆板展开的那一根轴，叫向上，不是天空的上方。"
                "两侧大帆板的卫星，最长的一横通常是帆板，向上沿着它，前向留在短的本体上。"
                "哈勃这类长筒望远镜，最长的是镜筒，前向沿着筒并指向镜口；旁边的帆板才是向上。"
            ),
        ).pack(anchor="w")

        shape = self._step(parent, 1)
        ttk.Label(
            shape,
            font=self.hint_font,
            wraplength=500,
            text="看帆板有几侧，不要按卫星名字分类。左右都有选 dual_wing。只有一侧选 single_wing。没有可辨认的帆板、只能看本体或镜筒，选 body_axis_only。同一类共用一个方向回归头。",
        ).pack(anchor="w")
        presets = ttk.Frame(shape)
        presets.pack(fill="x", pady=6)
        for name, caption in SHAPE_PRESETS:
            ttk.Button(
                presets,
                text=f"{name}    {caption}",
                command=lambda name=name: self._set_shape(name),
            ).pack(fill="x", pady=3)
        self.shape_class = ttk.Combobox(shape, font=self.font)
        self.shape_class.pack(fill="x", pady=(4, 0))

        forward = self._step(parent, 2)
        ttk.Label(
            forward,
            font=self.hint_font,
            wraplength=500,
            text="前向是载荷指向的那一头，不是整根轴的随便一端。镜筒要指向镜口，发动机要指向喷口。看这一头落在红、绿、蓝哪根轴的正向或负向，点对应按钮。图上出现橙色“前”。分不清哪一头时，先点一个方向，到第 5 步允许前向反向。",
        ).pack(anchor="w")
        self.forward_vars = self._direction_block(forward)

        upward = self._step(parent, 3)
        ttk.Label(
            upward,
            font=self.hint_font,
            wraplength=500,
            text="向上沿着帆板展开的方向。两侧帆板时，它通常是点云里最长的一横，不要把这根长轴标成前向。它必须和橙色前向垂直。帆板左右看起来一样时，正反都可以，到第 5 步勾选向上反向。完全没有帆板轴时，点“清空向上”，第 5 步选类型 3。",
        ).pack(anchor="w")
        self.up_vars, self.up_buttons = self._direction_block(upward, keep_buttons=True)
        ttk.Button(upward, text="清空向上", command=self._clear_up).pack(anchor="w", pady=(6, 0))

        symmetry = self._step(parent, 4)
        ttk.Label(
            symmetry,
            font=self.hint_font,
            wraplength=500,
            text="这里决定反方向算不算对。点云里分不清镜口在哪一头时，选类型 2，并勾选前向反向；硬选类型 1 会把“轴对了、头反了”记成错误。帆板两边一样时，再勾向上反向。两个方向都能分清唯一的一头，才选类型 1，并且两个勾都不选。类型 3 只留前向。",
        ).pack(anchor="w", pady=(0, 4))
        self.symmetry = tk.IntVar(value=0)
        choices = (
            (1, "类型 1    载荷和帆板都只有一个正方向"),
            (2, "类型 2    至少有一个方向反过来也算对"),
            (3, "类型 3    没有帆板轴，只标前向"),
        )
        for value, label in choices:
            ttk.Radiobutton(
                symmetry,
                text=label,
                value=value,
                variable=self.symmetry,
                command=self._symmetry_changed,
            ).pack(anchor="w", pady=3)
        self.forward_flip = tk.BooleanVar()
        self.up_flip = tk.BooleanVar()
        self.forward_flip_button = ttk.Checkbutton(symmetry, text="前向反过来也可以：分不清载荷在哪一头", variable=self.forward_flip)
        self.up_flip_button = ttk.Checkbutton(symmetry, text="向上反过来也可以：帆板两边一样", variable=self.up_flip)
        self.forward_flip_button.pack(anchor="w", pady=(8, 2))
        self.up_flip_button.pack(anchor="w")

        finish = self._step(parent, 5)
        ttk.Label(
            finish,
            font=self.hint_font,
            wraplength=500,
            text="看橙色“前”是否指向载荷那一头，紫色“上”是否沿着帆板。上面的蓝框如果提示最长轴和你的选择不一致，先改箭头或改反向开关，再勾选已复核并保存。Ctrl+S 同样保存。",
        ).pack(anchor="w")
        self.reviewed = tk.BooleanVar()
        ttk.Checkbutton(finish, text="已复核，这架可以用于训练", variable=self.reviewed).pack(anchor="w", pady=6)
        ttk.Label(finish, text="备注（可选）", font=self.hint_font).pack(anchor="w")
        self.notes = tk.Text(finish, height=3, font=self.font, wrap="word")
        self.notes.pack(fill="x", pady=(2, 0))

    def _step(self, parent, number: int) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text=self.step_titles[number], padding=12)
        frame.pack(fill="x", padx=6, pady=6)
        self.step_frames.append(frame)
        return frame

    def _direction_block(self, parent, keep_buttons: bool = False):
        variables = [tk.StringVar(), tk.StringVar(), tk.StringVar()]
        buttons = []
        for labels in (("+X", "+Y", "+Z"), ("-X", "-Y", "-Z")):
            row = ttk.Frame(parent)
            row.pack(fill="x", pady=3)
            for label in labels:
                vector = DIRECTIONS[label]
                background, foreground = DIRECTION_COLOR[label]
                button = tk.Button(
                    row,
                    text=label,
                    font=self.font,
                    bg=background,
                    fg=foreground,
                    activebackground=background,
                    activeforeground=foreground,
                    relief="raised",
                    padx=8,
                    pady=8,
                    command=lambda vector=vector, variables=variables: self._set_vector(variables, vector),
                )
                button.pack(side="left", padx=3, expand=True, fill="x")
                buttons.append(button)
        entries = ttk.Frame(parent)
        entries.pack(fill="x")
        for axis, variable in zip("XYZ", variables):
            ttk.Label(entries, text=axis, font=self.hint_font).pack(side="left", padx=(0, 4))
            ttk.Entry(entries, textvariable=variable, width=6, font=self.font).pack(side="left", padx=(0, 12))
        if keep_buttons:
            return variables, buttons
        return variables

    def _set_shape(self, name: str) -> None:
        self.shape_class.set(name)
        self._mark_dirty()

    def _clear_up(self) -> None:
        self._put_vector(self.up_vars, None)
        self._draw()

    def _set_vector(self, variables: list[tk.StringVar], vector: tuple[int, int, int]) -> None:
        for variable, value in zip(variables, vector):
            variable.set(str(value))
        self._draw()

    def _mark_dirty(self, *_args) -> None:
        if self.loading:
            return
        self.dirty = True
        self._refresh_guide()

    def _refresh_guide(self) -> None:
        step, text, error = self._next_instruction()
        self.guide.configure(
            text=text,
            bg="#fdecea" if error else "#fff4d6",
            fg="#7f1d1d" if error else "#1a1a1a",
        )
        self.axis_check.configure(text=self._axis_advice())
        for index, frame in enumerate(self.step_frames):
            current = index + 1 == step
            frame.configure(style="Current.TLabelframe" if current else "TLabelframe")
            frame.configure(text=("▶ " if current else "") + self.step_titles[index])
        if step != self.shown_step:
            self.shown_step = step
            self.after_idle(lambda: self._reveal_step(step))

    def _next_instruction(self) -> tuple[int, str, bool]:
        shape = self.shape_class.get().strip()
        forward, forward_error = self._read_vector(self.forward_vars, "前向")
        up, up_error = self._read_vector(self.up_vars, "向上")
        symmetry = self.symmetry.get()
        if forward_error:
            return 3, forward_error + "。三个格子都填数字，或全部留空。", True
        if up_error:
            return 4, up_error + "。三个格子都填数字，或点“清空向上”。", True
        if forward is not None and up is not None:
            cosine = abs(float(np.dot(forward, up) / (np.linalg.norm(forward) * np.linalg.norm(up))))
            if cosine > 0.95:
                return 4, "前向和向上几乎平行。向上要改成帆板展开的方向，不能和橙色箭头指着同一边。", True
        if not shape and forward is None and symmetry not in (1, 2, 3):
            return 1, "现在请做第 1 步。转点云，指出两根轴：载荷指向的那一头，以及帆板展开的那一横。最长的一横多半是帆板；只有它明显是望远镜筒时，最长轴才是前向。", False
        if not shape:
            return 2, "现在请做第 2 步。左右帆板都有，点 dual_wing。只有一边有帆板，点 single_wing。看不到帆板，点 body_axis_only。", False
        if forward is None:
            return 3, "现在请做第 3 步。找到载荷、镜口或喷口，看它指向红、绿、蓝哪根轴的哪一头，点前向按钮。橙色“前”要指向那一头，不是指向尾巴。", False
        if symmetry not in (1, 2, 3):
            return 4, "现在请做第 4 步。沿着帆板点向上。两侧帆板时，它通常是最长的一横。没有帆板轴就清空向上，并在第 5 步选类型 3。", False
        if symmetry in (1, 2) and up is None:
            return 4, "现在请做第 4 步。类型 1 和 2 都要有向上，方向沿着帆板，并且和橙色前向垂直。", False
        if symmetry == 1 and (self.forward_flip.get() or self.up_flip.get()):
            return 5, "类型 1 表示两个方向都不能反过来。请取消下面的勾选；如果反过来也算对，改选类型 2。", True
        if symmetry == 2 and not (self.forward_flip.get() or self.up_flip.get()):
            return 5, "类型 2 至少要勾一个“反过来也可以接受”。两个方向都不能反时，改选类型 1。", True
        if symmetry == 3 and up is not None:
            return 4, "类型 3 只保留前向。点“清空向上”，两个反向开关也不要勾。", True
        if symmetry == 3 and (self.forward_flip.get() or self.up_flip.get()):
            return 5, "类型 3 不能勾反向开关。请取消勾选。", True
        if not self.reviewed.get():
            return 6, "现在请做第 6 步。先看蓝框：最长轴如果和帆板、载荷对不上，先改箭头或改反向开关。确认后勾选已复核，再保存。", False
        return 6, "这一架已保存为复核完成。若蓝框仍提示最长轴和箭头不一致，可以改完再保存一次。", False

    def _reveal_step(self, step: int) -> None:
        if not 1 <= step <= len(self.step_frames):
            return
        self.form_canvas.update_idletasks()
        frame = self.step_frames[step - 1]
        total = max(self.form_inner.winfo_height(), 1)
        self.form_canvas.yview_moveto(max(0, frame.winfo_y() - 8) / total)

    def _form_resized(self, _event) -> None:
        self.form_canvas.configure(scrollregion=self.form_canvas.bbox("all"))

    def _form_canvas_resized(self, event) -> None:
        self.form_canvas.itemconfigure(self.form_window, width=event.width)

    def _right_resized(self, event) -> None:
        width = max(280, event.width - 48)
        self.guide.configure(wraplength=width)
        self.axis_check.configure(wraplength=width)
        self.heading.configure(wraplength=width)
        self.status.configure(wraplength=width)
        for frame in self.step_frames:
            for child in frame.winfo_children():
                if isinstance(child, ttk.Label):
                    child.configure(wraplength=max(240, width - 48))

    def _bind_form_scroll(self, widget) -> None:
        widget.bind("<Button-4>", self._on_form_scroll)
        widget.bind("<Button-5>", self._on_form_scroll)
        for child in widget.winfo_children():
            self._bind_form_scroll(child)

    def _on_form_scroll(self, event) -> str:
        self.form_canvas.yview_scroll(-1 if event.num == 4 else 1, "units")
        return "break"

    def _visible_indexes(self) -> list[int]:
        if not self.only_open.get():
            return list(range(len(self.records)))
        return [index for index, record in enumerate(self.records) if not record.get("reviewed")]

    def _fill_list(self) -> None:
        self.model_list.delete(0, "end")
        for index in self._visible_indexes():
            record = self.records[index]
            mark = "已复核" if record.get("reviewed") else "未标注"
            self.model_list.insert("end", f"{mark}   {record['id']}   {record['name']}")
        self._highlight_list()

    def _highlight_list(self) -> None:
        visible = self._visible_indexes()
        if self.index not in visible:
            return
        position = visible.index(self.index)
        self.model_list.selection_clear(0, "end")
        self.model_list.selection_set(position)
        self.model_list.see(position)

    def _select_list(self, _event) -> None:
        if self.loading:
            return
        selection = self.model_list.curselection()
        if not selection:
            return
        target = self._visible_indexes()[selection[0]]
        if target != self.index:
            self._goto(target)

    def _show(self, index: int) -> None:
        self.index = index
        record = self.records[index]
        self.loading = True
        self.heading.configure(text=f"{record['id']}   {record['name']}")
        done = sum(bool(item.get("reviewed")) for item in self.records)
        self.progress.configure(text=f"进度 {done} / 100 已复核")
        self.shape_class.configure(values=sorted({item.get("shape_class") for item in self.records if item.get("shape_class")}))
        self.shape_class.set(record.get("shape_class") or "")
        self.symmetry.set(record.get("symmetry") or 0)
        self._put_vector(self.forward_vars, record.get("forward"))
        self._put_vector(self.up_vars, record.get("up"))
        self.forward_flip.set(bool(record.get("allow_forward_flip")))
        self.up_flip.set(bool(record.get("allow_up_flip")))
        self.reviewed.set(bool(record.get("reviewed")))
        self.notes.delete("1.0", "end")
        self.notes.insert("1.0", record.get("notes") or "")
        self._symmetry_changed()
        self._fill_list()
        self.loading = False
        self.dirty = False
        self.zoom = 1.0
        self.shown_step = 0
        self._draw()
        self._refresh_guide()
        self.status.configure(text="")

    def _put_vector(self, variables: list[tk.StringVar], value) -> None:
        vector = value if isinstance(value, list) and len(value) == 3 else ["", "", ""]
        for variable, item in zip(variables, vector):
            variable.set("" if item is None else str(item))

    def _symmetry_changed(self) -> None:
        only_forward = self.symmetry.get() == 3
        state = "disabled" if only_forward else "normal"
        if only_forward and not self.loading:
            self._put_vector(self.up_vars, None)
            self.up_flip.set(False)
            self.forward_flip.set(False)
        for button in self.up_buttons:
            button.configure(state=state)
        self.up_flip_button.configure(state=state)
        self.forward_flip_button.configure(state="disabled" if only_forward else "normal")

    def _read_vector(self, variables: list[tk.StringVar], label: str) -> tuple[list[float] | None, str | None]:
        text = [variable.get().strip() for variable in variables]
        if not any(text):
            return None, None
        if not all(text):
            return None, f"{label}需要三个数，或全部留空"
        try:
            vector = [float(item) for item in text]
        except ValueError:
            return None, f"{label}必须是数字"
        if not np.isfinite(vector).all() or float(np.linalg.norm(vector)) < 1e-6:
            return None, f"{label}不能是零向量"
        return vector, None

    def _form_record(self) -> tuple[dict, str | None]:
        forward, forward_error = self._read_vector(self.forward_vars, "前向")
        up, up_error = self._read_vector(self.up_vars, "向上")
        error = forward_error or up_error
        symmetry = self.symmetry.get() or None
        shape = self.shape_class.get().strip() or None
        record = dict(self.records[self.index])
        record.update({
            "shape_class": shape,
            "symmetry": symmetry,
            "forward": forward,
            "up": up,
            "allow_forward_flip": bool(self.forward_flip.get()),
            "allow_up_flip": bool(self.up_flip.get()),
            "reviewed": bool(self.reviewed.get()),
            "notes": self.notes.get("1.0", "end").strip(),
        })
        if record["reviewed"]:
            error = error or self._review_error(record)
        return record, error

    def _review_error(self, record: dict) -> str | None:
        if not record["shape_class"]:
            return "复核前要先选择形状类别"
        symmetry = record["symmetry"]
        if symmetry not in (1, 2, 3):
            return "复核前要选择对称类型"
        if record["forward"] is None:
            return "复核前要指定前向"
        if symmetry == 3 and record["up"] is not None:
            return "类型 3 的向上要留空"
        if symmetry != 3 and record["up"] is None:
            return "类型 1 和 2 要填写向上"
        if record["forward"] is not None and record["up"] is not None:
            cosine = abs(float(np.dot(record["forward"], record["up"]) / (np.linalg.norm(record["forward"]) * np.linalg.norm(record["up"]))))
            if cosine > 0.95:
                return "前向和向上接近平行"
        if symmetry == 1 and (record["allow_forward_flip"] or record["allow_up_flip"]):
            return "类型 1 不能勾选反向"
        if symmetry == 2 and not (record["allow_forward_flip"] or record["allow_up_flip"]):
            return "类型 2 至少勾选一个反向"
        if symmetry == 3 and (record["allow_forward_flip"] or record["allow_up_flip"]):
            return "类型 3 不能勾选反向"
        return None

    def _draw(self) -> None:
        record = self.records[self.index]
        cloud = WORKSPACE / record["cloud"]
        elev, azim = self.axes.elev, self.axes.azim
        self.axes.cla()
        self.long_axis = None
        if not cloud.is_file():
            self.axes.set_title("点云文件不存在")
            self.canvas.draw_idle()
            return
        with np.load(cloud) as saved:
            points = saved["points"][:, :3]
        self.view_center = points.mean(axis=0)
        self.point_count = len(points)
        distance = np.linalg.norm(points - self.view_center, axis=1)
        self.base_radius = max(float(np.quantile(distance, 0.98)) + 0.04, 0.15)
        self.long_axis = self._longest_file_axis(points)
        self.scatter = self.axes.scatter(
            points[:, 0], points[:, 1], points[:, 2], c=points[:, 2], s=self._point_size(), cmap="viridis", linewidths=0, alpha=0.9,
        )
        axis_length = self.base_radius * 0.8
        for axis, color, label in zip(np.eye(3), ("r", "g", "b"), "XYZ"):
            end = axis * axis_length
            self.axes.plot([0, end[0]], [0, end[1]], [0, end[2]], color=color, linewidth=2.5)
            self.axes.text(*end, label, color=color, fontsize=13)
        forward, _ = self._read_vector(self.forward_vars, "前向")
        up, _ = self._read_vector(self.up_vars, "向上")
        self._draw_choice(forward, "orange", "前")
        self._draw_choice(up, "purple", "上")
        self.axes.view_init(elev=elev if elev is not None else 20, azim=azim if azim is not None else -60)
        self._apply_zoom()
        self.axes.set_title(record["name"], fontsize=13)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _longest_file_axis(self, points: np.ndarray) -> str:
        centered = points - points.mean(axis=0)
        covariance = centered.T @ centered / max(len(centered), 1)
        values, vectors = np.linalg.eigh(covariance)
        axis = vectors[:, int(np.argmax(values))]
        return "XYZ"[int(np.argmax(np.abs(axis)))]

    def _file_axis_name(self, vector: list[float] | None) -> str | None:
        if vector is None:
            return None
        array = np.asarray(vector, dtype=float)
        array = array / np.linalg.norm(array)
        index = int(np.argmax(np.abs(array)))
        if abs(float(array[index])) < 0.7:
            return "斜向"
        sign = "+" if array[index] > 0 else "-"
        return sign + "XYZ"[index]

    def _axis_advice(self) -> str:
        long_axis = self.long_axis or "未知"
        forward, _ = self._read_vector(self.forward_vars, "前向")
        up, _ = self._read_vector(self.up_vars, "向上")
        forward_name = self._file_axis_name(forward)
        up_name = self._file_axis_name(up)
        lines = [f"这朵点云最长的方向接近 {long_axis} 轴。"]
        if forward_name:
            lines.append(f"你的前向在 {forward_name}。")
        if up_name:
            lines.append(f"你的向上在 {up_name}。")
        shape = self.shape_class.get().strip()
        if forward_name and up_name and forward_name[1:] == up_name[1:] and forward_name != "斜向":
            lines.append("前向和向上落在同一根轴上，必须改掉一根。")
        elif shape == "dual_wing" and forward_name and up_name and forward_name.endswith(long_axis) and not up_name.endswith(long_axis):
            lines.append("双翼卫星里，最长轴通常是帆板，应标成向上。只有你确认最长的是望远镜筒或发动机轴时，才把前向留在这里。")
        elif shape == "body_axis_only" and forward_name and not forward_name.endswith(long_axis):
            lines.append("没有帆板时，前向通常沿着本体或镜筒，也就是这根最长轴。请确认载荷是不是在侧面。")
        if self.symmetry.get() in (1, 2) and forward is not None and not self.forward_flip.get():
            lines.append("现在不允许前向反向。点云里分不清载荷在哪一头时，选类型 2，并勾选前向反向。")
        elif self.forward_flip.get():
            lines.append("已允许前向反向：网络只要找对这根轴，两头都算对。")
        return "".join(lines)

    def _point_size(self) -> float:
        return float(np.clip(16 / self.zoom, 6, 80))

    def _apply_zoom(self) -> None:
        radius = self.base_radius / self.zoom
        center = self.view_center
        self.axes.set_xlim(center[0] - radius, center[0] + radius)
        self.axes.set_ylim(center[1] - radius, center[1] + radius)
        self.axes.set_zlim(center[2] - radius, center[2] + radius)
        if self.scatter is not None:
            self.scatter.set_sizes(np.full(self.point_count, self._point_size()))

    def _change_zoom(self, factor: float) -> None:
        self.zoom = float(np.clip(self.zoom * factor, 0.35, 8))
        self._apply_zoom()
        self.canvas.draw_idle()

    def _reset_zoom(self) -> None:
        self.zoom = 1.0
        self._apply_zoom()
        self.canvas.draw_idle()

    def _on_scroll(self, event) -> None:
        if event.button in ("up", 4):
            self._change_zoom(1.15)
        elif event.button in ("down", 5):
            self._change_zoom(1 / 1.15)

    def _draw_choice(self, vector: list[float] | None, color: str, label: str) -> None:
        if vector is None:
            return
        end = np.asarray(vector, dtype=float)
        end = end / np.linalg.norm(end) * 0.95
        self.axes.plot([0, end[0]], [0, end[1]], [0, end[2]], color=color, linewidth=3.5)
        self.axes.text(*end, label, color=color, fontsize=14)

    def _save(self) -> bool:
        record, error = self._form_record()
        if error:
            self.guide.configure(text=error, bg="#fdecea", fg="#7f1d1d")
            self.status.configure(text=error)
            return False
        self.records[self.index] = record
        temporary = ANNOTATION.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(ANNOTATION)
        self.dirty = False
        self._show(self.index)
        self.status.configure(text=f"已保存 {record['id']}")
        return True

    def _save_key(self, _event) -> str:
        self._save()
        return "break"

    def _goto(self, index: int) -> None:
        if index == self.index or not self._confirm():
            self._highlight_list()
            return
        self._show(index)

    def _confirm(self) -> bool:
        if not self.dirty:
            return True
        answer = messagebox.askyesnocancel("未保存", "当前标注还没保存。要先保存吗？")
        if answer is None:
            return False
        if answer:
            return self._save()
        return True

    def _prev(self) -> None:
        visible = self._visible_indexes()
        position = visible.index(self.index) if self.index in visible else 0
        self._goto(visible[max(0, position - 1)])

    def _next(self) -> None:
        visible = self._visible_indexes()
        position = visible.index(self.index) if self.index in visible else -1
        self._goto(visible[min(len(visible) - 1, position + 1)])

    def _next_open(self) -> None:
        for offset in range(1, len(self.records) + 1):
            index = (self.index + offset) % len(self.records)
            if not self.records[index].get("reviewed"):
                self._goto(index)
                return

    def _key_prev(self, event) -> None:
        if isinstance(event.widget, (ttk.Entry, tk.Text, ttk.Combobox)):
            return
        self._prev()

    def _key_next(self, event) -> None:
        if isinstance(event.widget, (ttk.Entry, tk.Text, ttk.Combobox)):
            return
        self._next()

    def _close(self) -> None:
        if self._confirm():
            self.destroy()


def main() -> None:
    Annotator().mainloop()


if __name__ == "__main__":
    main()
