# -*- coding: utf-8 -*-
"""微塑料检测分析报告（docx）—— 三张统计图 + 分析结论。

对齐师兄软件「结果分析」页的四块内容（2026-11-29 定口径）：
    图1 类别构成        水平条形图，每类数量 + 占比
    图2 粒径分布直方图  等宽区间，末柱为极端粒径汇总
    图3 类别粒径范围    箱线图（我们这批最大 266μm，不需要师兄那种断轴）
    分析结论            覆盖样本数 / 检出总数 / 主要类别 / 中位数 / 四分位 / 异常点

数据来源：mp_physical.py 出的《微塑料物化信息表.xlsx》（附表1-1），
    不重新切掩膜，所以两边数字天然一致。

用法：
    python tools/mp_report.py --dir "1129实验/第二组"
    python tools/mp_report.py --xlsx <xlsx路径> --out <docx路径>

输出（默认 <批次>/05_结果表/）：
    微塑料检测分析报告.docx
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# 中文字体：Windows 优先雅黑，其次黑体；都没有就退回默认（会显示方框，但不会崩）
for _f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"):
    if any(_f in f.name for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_f]
        break
plt.rcParams["axes.unicode_minus"] = False

# 类别配色（与师兄界面一致：颗粒紫 / 纤维橙 / 球绿 / 片青 / 碎屑蓝）
CLASS_ORDER = ["颗粒状", "纤维状", "球状", "片状", "碎屑状"]
CLASS_COLOR = {
    "颗粒状": "#9C27B0",
    "纤维状": "#FF9800",
    "球状": "#4CAF50",
    "片状": "#0097A7",
    "碎屑状": "#2979FF",
}
CLASS_EN = {
    "颗粒状": "Granule",
    "纤维状": "Fiber",
    "球状": "Sphere",
    "片状": "Film",
    "碎屑状": "Fragment",
}


def read_xlsx(path):
    """读附表1-1（从第 6 行表头、第 7 行起数据）。"""
    from openpyxl import load_workbook

    wb = load_workbook(path, data_only=True, read_only=True)
    ws = wb[wb.sheetnames[0]]
    rows = list(ws.iter_rows(values_only=True))
    head_i = next((i for i, r in enumerate(rows) if r and r[0] == "样品编号"), None)
    if head_i is None:
        raise SystemExit("xlsx 里找不到表头行（第一列应为「样品编号」）")
    head = [str(c) if c is not None else "" for c in rows[head_i]]
    out = []
    for r in rows[head_i + 1 :]:
        if not r or r[0] is None and r[3] is None and r[4] is None:
            continue
        rec = {head[i]: r[i] for i in range(min(len(head), len(r)))}
        raw = rec.get("等效直径Deq (μm)")
        try:
            rec["_deq"] = float(raw)  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError):
            continue
        rec["_cls"] = str(rec.get("形态类别") or "")
        out.append(rec)
        if len(out) >= 20000:
            break
    wb.close()
    return out


def fig_composition(classes, path):
    """图1：类别构成（水平条形图，数量 + 占比）。"""
    labels = [c for c in CLASS_ORDER if classes.get(c)]
    vals = [classes[c] for c in labels]
    total = sum(vals)
    order = np.argsort(vals)[::-1]
    labels = [labels[i] for i in order]
    vals = [vals[i] for i in order]

    fig, ax = plt.subplots(figsize=(7.4, 3.1), dpi=200)
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=[CLASS_COLOR.get(c, "#607D8B") for c in labels], height=0.62)
    for yi, v in zip(y, vals):
        ax.text(
            v + total * 0.012,
            yi,
            "{} · {:.1f}%".format(v, 100.0 * v / total),
            va="center",
            ha="left",
            fontsize=9,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(["{}\n{}".format(c, CLASS_EN.get(c, "")) for c in labels], fontsize=9)
    ax.set_xlabel("检出数量（个）", fontsize=10)
    ax.set_title("类别构成", fontsize=12, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.28 if vals else 1)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_histogram(deq, path, nbins=11):
    """图2：粒径分布直方图（等宽区间 + 末柱汇总极端值，同师兄口径）。"""
    deq = np.asarray(deq, dtype=float)
    lo, hi = float(deq.min()), float(np.percentile(deq, 99))
    if hi <= lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, nbins + 1)
    counts, _ = np.histogram(deq[deq <= hi], bins=edges)
    tail = int((deq > hi).sum())
    xs = np.arange(len(counts) + 1)
    heights = np.array([int(c) for c in counts] + [tail], dtype=float)
    fig, ax = plt.subplots(figsize=(7.4, 3.0), dpi=200)
    ax.bar(xs + 0.5, heights, width=0.92, color="#1E88E5")
    labels = ["{:.0f}-{:.0f}".format(edges[i], edges[i + 1]) for i in range(len(counts))]
    labels.append("> {:.0f}".format(hi))
    ax.set_xticks(xs + 0.5)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("粒径区间（μm）", fontsize=10)
    ax.set_ylabel("频数", fontsize=10)
    ax.set_title("粒径分布直方图", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if tail:
        ax.text(
            len(counts) + 0.5,
            float(heights.max()) * 1.02,
            "末柱为\n极端粒径汇总",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#555555",
        )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path, labels, heights


def fig_box(groups, path):
    """图3：类别粒径范围（箱线图）。"""
    labels = [c for c in CLASS_ORDER if c in groups and len(groups[c]) > 0]
    data = [groups[c] for c in labels]
    fig, ax = plt.subplots(figsize=(7.4, 3.1), dpi=200)
    bp = ax.boxplot(
        data,
        patch_artist=True,
        widths=0.55,
        showfliers=True,
        medianprops={"color": "#111111", "linewidth": 1.4},
        flierprops={
            "marker": "o",
            "markersize": 2.6,
            "markerfacecolor": "#E53935",
            "markeredgecolor": "none",
            "alpha": 0.75,
        },
    )
    for patch, c in zip(bp["boxes"], labels):
        patch.set_facecolor(CLASS_COLOR.get(c, "#607D8B"))
        patch.set_alpha(0.85)
        patch.set_edgecolor("#333333")
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(["{}\nn={}".format(c, len(groups[c])) for c in labels], fontsize=9)
    ax.set_ylabel("等效直径 Deq（μm）", fontsize=10)
    ax.set_title("类别粒径范围", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def build_docx(out_path, ctx):
    """把三张图 + 结论拼成 docx。"""
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Microsoft YaHei"
    st.font.size = Pt(10.5)

    t = doc.add_heading("微塑料检测分析报告", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(
        "批次：{}　　标定：{:.4f} px/μm（{:.2f} px/mm）　　图像：{}".format(
            ctx["batch"], ctx["px_per_um"], ctx["px_per_um"] * 1000, ctx["image_name"]
        )
    )
    run.font.size = Pt(9)
    run.font.color.rgb = None

    doc.add_heading("一、检测概况", level=1)
    kpi = [
        ("检出总数", "{} 个".format(ctx["total"])),
        ("平均粒径", "{:.1f} μm".format(ctx["mean"])),
        ("中位粒径", "{:.1f} μm".format(ctx["median"])),
        ("主要类别", "{} · {:.0f}%".format(ctx["main_class"], ctx["main_pct"])),
    ]
    tbl = doc.add_table(rows=2, cols=len(kpi))
    tbl.style = "Light Grid Accent 1"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, (k, v) in enumerate(kpi):
        c0 = tbl.cell(0, j)
        c0.text = k
        c0.paragraphs[0].runs[0].font.size = Pt(9)
        c0.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c1 = tbl.cell(1, j)
        c1.text = v
        c1.paragraphs[0].runs[0].font.size = Pt(14)
        c1.paragraphs[0].runs[0].bold = True
        c1.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("二、统计图表", level=1)
    for cap, path in (
        ("图1　类别构成（各类数量与占比）", ctx["fig1"]),
        ("图2　粒径分布直方图（末柱为极端粒径汇总）", ctx["fig2"]),
        ("图3　类别粒径范围（箱线图，n 为各类数量）", ctx["fig3"]),
    ):
        doc.add_paragraph(cap).runs[0].font.size = Pt(9)
        doc.add_picture(path, width=Cm(13.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("三、分析结论", level=1)
    for line in ctx["conclusions"]:
        para = doc.add_paragraph(line, style="List Bullet")
        para.runs[0].font.size = Pt(10)

    doc.add_heading("四、方法学与判据（口径透明）", level=1)
    doc.add_paragraph(
        "成像：显微荧光成像，4 行 × 4 列视场扫描，步距 5.0 mm，单帧 2592×1944；"
        "拼接用逐帧特征配准 + Voronoi 最近帧硬缝（同一颗粒只落一次）。"
    ).runs[0].font.size = Pt(9.5)
    doc.add_paragraph(
        "检测与分割：板端 YOLO 出候选框，PC 端在框内做局部 Otsu 分割取最大连通域作为颗粒掩膜，"
        "掩膜为空（框住计数板亮线/背景）的框按噪声剔除。"
    ).runs[0].font.size = Pt(9.5)
    doc.add_paragraph(
        "测量：等效直径 Deq=2√(A/π)；圆形度 C=4πA/P²；紧凑度 Comp=A/A_convex；"
        "长宽比 AR=L/W（最小外接矩形）；球形度 S=Deq/L；纤维指数 FI=L/Deq；"
        "费雷特直径取轮廓点对最大距离。"
    ).runs[0].font.size = Pt(9.5)
    doc.add_paragraph("形态分类判据（按优先级顺序判定）：").runs[0].font.size = Pt(9.5)
    rule_tbl = doc.add_table(rows=1, cols=2)
    rule_tbl.style = "Light List Accent 1"
    rule_tbl.rows[0].cells[0].text = "形态类别"
    rule_tbl.rows[0].cells[1].text = "判定条件"
    for name, cond in ctx["rules"]:
        cells = rule_tbl.add_row().cells
        cells[0].text = name
        cells[1].text = cond
    for row in rule_tbl.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(9)

    doc.add_paragraph(
        "标定：计数板边长 20 mm 作为标尺，在拼图上取板框亮线像素跨度 ÷ 20 mm；"
        "本批 {:.2f} px/mm，即 1 px ≈ {:.2f} μm。".format(
            ctx["px_per_um"] * 1000, 1.0 / ctx["px_per_um"]
        )
    ).runs[0].font.size = Pt(9.5)

    doc.save(out_path)
    return out_path


def run(args) -> int:
    root = args.dir or ""
    xlsx = args.xlsx or os.path.join(root, "05_结果表", "微塑料物化信息表.xlsx")
    if not os.path.isfile(xlsx):
        print("物化信息表读不到:", xlsx)
        print('先跑：python tools/mp_physical.py --dir "{}"'.format(root))
        return 2
    recs = read_xlsx(xlsx)
    if not recs:
        print("xlsx 里没读到颗粒数据:", xlsx)
        return 3

    out_dir = args.out_dir or os.path.dirname(xlsx)
    fig_dir = args.fig_dir or os.path.join(out_dir, "_图")
    try:
        os.makedirs(fig_dir, exist_ok=True)
    except OSError as exc:
        print("图目录建不了 {}：{}".format(fig_dir, exc))
        return 3

    deq = np.array([r["_deq"] for r in recs], dtype=float)
    classes = Counter(r["_cls"] for r in recs)
    groups = {
        c: deq[np.array([r["_cls"] == c for r in recs], dtype=bool)]
        for c in CLASS_ORDER
        if classes.get(c)
    }
    px_um = args.px_per_um if args.px_per_um > 0 else 0.3322

    f1 = fig_composition(classes, os.path.join(fig_dir, "图1_类别构成.png"))
    f2, _labels, _h = fig_histogram(deq, os.path.join(fig_dir, "图2_粒径分布直方图.png"))
    f3 = fig_box(groups, os.path.join(fig_dir, "图3_类别粒径范围.png"))

    q1, q2, q3 = np.percentile(deq, [25, 50, 75])
    main_class, main_n = classes.most_common(1)[0]
    iqr = q3 - q1
    n_out = int(((deq < q1 - 1.5 * iqr) | (deq > q3 + 1.5 * iqr)).sum())
    mean, med = float(deq.mean()), float(np.median(deq))

    conclusions = [
        "本次汇总覆盖 1 个样本（{}），共检出 {} 个目标。".format(
            os.path.basename(root.rstrip("\\/")) or "本批次", len(recs)
        ),
        "{}为主要类别，占 {:.1f}%（{} 个）；其余为{}。".format(
            main_class,
            100.0 * main_n / len(recs),
            main_n,
            "、".join(
                "{} {:.1f}%".format(c, 100.0 * classes[c] / len(recs))
                for c in CLASS_ORDER
                if classes.get(c) and c != main_class
            ),
        ),
        "粒径中位数为 {:.1f} μm，四分位范围 {:.1f}–{:.1f} μm（最小 {:.1f}，最大 {:.1f}）。".format(
            med, q1, q3, float(deq.min()), float(deq.max())
        ),
        "平均值 {:.1f} μm {}".format(
            mean,
            "与中位数接近（偏差 {:.1f}%），粒径分布整体较为均衡。".format(
                abs(mean - med) / max(med, 1e-6) * 100
            )
            if abs(mean - med) / max(med, 1e-6) < 0.25
            else "明显高于中位数（偏差 {:.1f}%），分布右偏，少数大颗粒拉高了均值。".format(
                (mean - med) / max(med, 1e-6) * 100
            ),
        ),
        "检测到 {} 个统计异常点（超出 1.5×IQR 范围），箱线图已用离群点标出；"
        "异常点不代表检测错误，建议结合原图复核其是否为大团絮/亮线误检。".format(n_out),
    ]
    for c in CLASS_ORDER:
        if c in groups and len(groups[c]) > 0:
            g = groups[c]
            conclusions.append(
                "{}：{} 个，粒径中位 {:.1f} μm（范围 {:.1f}–{:.1f}）。".format(
                    c, len(g), float(np.median(g)), float(g.min()), float(g.max())
                )
            )

    rules = [
        ("纤维状 Fiber", "长宽比 AR ≥ 2.2（细长；等价于纤维指数 FI ≥ 2.2）"),
        ("片状 Film", "紧凑度 Comp < 0.9 且 圆形度 C < 0.55 且 最长轴 L ≥ 60 μm"),
        ("球状 Sphere", "圆形度 C ≥ 0.75 且 AR ≤ 1.3 且 Comp ≥ 0.85"),
        ("碎屑状 Fragment", "等效直径 Deq < 25 μm 且 C < 0.6"),
        ("颗粒状 Granule", "不满足以上四类（成块但边界不规则）"),
    ]

    docx = args.out or os.path.join(out_dir, "微塑料检测分析报告.docx")
    ctx = {
        "batch": os.path.basename(root.rstrip("\\/")) or "本批次",
        "px_per_um": px_um,
        "image_name": "总拼接_去重.png",
        "total": len(recs),
        "mean": mean,
        "median": med,
        "main_class": main_class,
        "main_pct": 100.0 * main_n / len(recs),
        "fig1": f1,
        "fig2": f2,
        "fig3": f3,
        "conclusions": conclusions,
        "rules": rules,
    }
    try:
        build_docx(docx, ctx)
    except Exception as exc:  # noqa: BLE001
        print("docx 写失败 {}：{}".format(docx, exc))
        return 4

    print("批次:", root or xlsx)
    print("颗粒:", len(recs), " 中位 %.1f μm  平均 %.1f μm" % (med, mean))
    print("类别:", dict(classes))
    print("三图:", fig_dir)
    print("报告:", docx)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="微塑料检测分析报告（三图 + 结论 → docx）")
    ap.add_argument("--dir", default="", help="批次目录")
    ap.add_argument(
        "--xlsx", default="", help="物化信息表路径（默认 <批次>/05_结果表/微塑料物化信息表.xlsx）"
    )
    ap.add_argument("--out", default="", help="docx 输出路径")
    ap.add_argument("--out-dir", default="", help="输出目录（默认与 xlsx 同目录）")
    ap.add_argument("--fig-dir", default="", help="三张图的存放目录（默认 <输出目录>/_图）")
    ap.add_argument("--px-per-um", type=float, default=0.0, help="标定 px/μm（只影响封面标注文字）")
    args = ap.parse_args()
    if not args.dir and not args.xlsx:
        ap.error("至少给 --dir 或 --xlsx")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
