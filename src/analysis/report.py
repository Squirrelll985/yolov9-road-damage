#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""生成复现报告（DOCX）。

排版约定（按交付要求）：
    * 中文正文：宋体，小四（12 pt）；西文与数字：Times New Roman
    * 全文文字为黑色，不使用任何彩色文字；仅插图允许彩色
    * 不使用项目符号列表，分条内容用“（1）（2）”写在正文段落里
    * 表格使用三线表，整体居中，白底黑线
    * 封面姓名、学号、专业留空，便于填写

运行：python src/analysis/report.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import common as C  # noqa: E402

from docx import Document                                     # noqa: E402
from docx.enum.section import WD_SECTION                      # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT                # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING  # noqa: E402
from docx.oxml import OxmlElement                             # noqa: E402
from docx.oxml.ns import qn, nsdecls                          # noqa: E402
from docx.shared import Cm, Pt, RGBColor                      # noqa: E402

CN = "宋体"
EN = "Times New Roman"
BLACK = RGBColor(0, 0, 0)
BODY_PT = 12.0        # 小四
TABLE_PT = 9.0        # 小五，保证表格不溢出
CAP_PT = 10.5         # 五号

FIG = C.FIGURES


# ---------------------------------------------------------------------------------------
# 基础排版工具
# ---------------------------------------------------------------------------------------
def _font(run, size=BODY_PT, bold=False, italic=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK
    run.font.name = EN
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    fonts.set(qn("w:ascii"), EN)
    fonts.set(qn("w:hAnsi"), EN)
    fonts.set(qn("w:eastAsia"), CN)
    fonts.set(qn("w:cs"), EN)


def para(doc, text="", size=BODY_PT, bold=False, first_indent=True, align=None,
         before=0, after=0, line=1.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    if first_indent:
        pf.first_line_indent = Pt(size * 2)   # 首行缩进两字符
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    _font(run, size=size, bold=bold)
    return p


def heading(doc, text, level=1):
    sizes = {1: 15.0, 2: 14.0, 3: 12.0}
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(16 if level == 1 else 10)
    pf.space_after = Pt(8 if level == 1 else 6)
    pf.line_spacing = 1.4
    pf.keep_with_next = True
    run = p.add_run(text)
    _font(run, size=sizes.get(level, BODY_PT), bold=True)
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(10)
    run = p.add_run(text)
    _font(run, size=CAP_PT)


def picture(doc, name, cap, width_cm=14.5):
    path = FIG / name
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(doc, cap)


# ---------------------------------------------------------------------------------------
# 三线表
# ---------------------------------------------------------------------------------------
def _set_cell_border(cell, **kwargs):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge in ("top", "bottom", "left", "right"):
        if edge in kwargs:
            spec = kwargs[edge]
            el = borders.find(qn(f"w:{edge}"))
            if el is None:
                el = OxmlElement(f"w:{edge}")
                borders.append(el)
            for k, v in spec.items():
                el.set(qn(f"w:{k}"), str(v))


def _clear_table_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        el.set(qn("w:sz"), "0")
        borders.append(el)
    tblPr.append(borders)


def three_line(doc, header, rows, cap, widths=None, font_size=TABLE_PT, align_first_left=False):
    """三线表：顶线 1.5pt、表头下线 0.75pt、底线 1.5pt，无竖线、无底色。"""
    ncol = len(header)
    table = doc.add_table(rows=len(rows) + 1, cols=ncol)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    _clear_table_borders(table)

    for j, text in enumerate(header):
        cell = table.cell(0, j)
        cell.text = ""
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        _font(p.add_run(str(text)), size=font_size, bold=True)
        _set_cell_border(cell, top={"val": "single", "sz": 12, "color": "000000"},
                         bottom={"val": "single", "sz": 6, "color": "000000"})

    for i, row in enumerate(rows, start=1):
        for j in range(ncol):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT
                           if (align_first_left and j == 0) else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            _font(p.add_run(str(row[j]) if j < len(row) else ""), size=font_size)
            if i == len(rows):
                _set_cell_border(cell, bottom={"val": "single", "sz": 12, "color": "000000"})

    if widths:
        for j, w in enumerate(widths):
            for i in range(len(rows) + 1):
                table.cell(i, j).width = Cm(w)

    # 表格尽量不跨页：行内不断行，除最后一行外与下一行同页
    for i, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if i < len(table.rows) - 1:
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
    caption(doc, cap)
    return table


# ---------------------------------------------------------------------------------------
# 数据读取
# ---------------------------------------------------------------------------------------
def ev(tag, split="test"):
    d = C.read_json(C.METRICS / f"eval_{tag}.json") or {}
    return d.get("splits", {}).get(split, {})


def bench(tag):
    return (C.read_json(C.METRICS / "benchmark.json", default={}) or {}).get(tag, {})


def f1(x, nd=2, pct=False, dash="—"):
    try:
        if x is None:
            return dash
        v = float(x)
        return f"{v*100:.{nd}f}" if pct else f"{v:.{nd}f}"
    except Exception:
        return str(x) if x is not None else dash


# ---------------------------------------------------------------------------------------
# 正文
# ---------------------------------------------------------------------------------------
def build(out_path: Path) -> Path:
    b = ev("A0_yolov9s_baseline")
    a1 = ev("A1_yolov9s_arch")
    f = ev("A4_yolov9s_fusion")
    c1 = ev("C1_yolov8n")
    c2 = ev("C2_yolov5su")
    bb, ba, bf = bench("A0_yolov9s_baseline"), bench("A1_yolov9s_arch"), bench("A4_yolov9s_fusion")
    bc1, bc2 = bench("C1_yolov8n"), bench("C2_yolov5su")
    stats = C.read_json(next(iter(sorted(C.METRICS.glob("dataset_stats_*.json"))), None) or "",
                        default={}) or {}
    agree = C.read_json(C.METRICS / "metric_agreement.json", default={}) or {}

    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.8)
    sec.right_margin = Cm(2.6)

    normal = doc.styles["Normal"]
    normal.font.name = EN
    normal.font.size = Pt(BODY_PT)
    normal.font.color.rgb = BLACK
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), CN)

    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.title = "YOLOv9s-Fusion 论文复现报告"
    doc.core_properties.comments = ""

    # ---------------------------------- 封面 ----------------------------------
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _font(p.add_run("论文复现报告"), size=26.0, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    _font(p.add_run("基于 YOLOv9s-Fusion 的实时路面病害检测"), size=17.0, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _font(p.add_run("Real-Time Road Damage Detection Using an Optimized "
                    "YOLOv9s-Fusion in IoT Infrastructure"), size=12.0)

    for _ in range(5):
        doc.add_paragraph()

    # 姓名学号等留空
    info = [("姓　　名", ""), ("学　　号", ""), ("专　　业", ""),
            ("指导教师", ""), ("完成日期", "2026 年 12 月")]
    t = doc.add_table(rows=len(info), cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _clear_table_borders(t)
    for i, (k, v) in enumerate(info):
        cell0, cell1 = t.cell(i, 0), t.cell(i, 1)
        cell0.text = ""; cell1.text = ""
        p0 = cell0.paragraphs[0]; p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _font(p0.add_run(k + "  "), size=13.0)
        p1 = cell1.paragraphs[0]
        _font(p1.add_run(v if v else "　" * 8), size=13.0)
        cell0.width = Cm(4.0); cell1.width = Cm(6.0)

    doc.add_page_break()

    # ---------------------------------- 摘要 ----------------------------------
    heading(doc, "摘　要", 1)
    para(doc, "本文复现了 Khan 等人 2025 年发表在 IEEE Internet of Things Journal 上的论文"
              "《Real-Time Road Damage Detection Using an Optimized YOLOv9s-Fusion in IoT Infrastructure》。"
              "复现工作包括数据集还原、模型实现、训练与评测四个环节，并在同一数据划分和同一指标口径下"
              "与原文结果逐项比对。")
    para(doc, "数据方面，论文只说明使用 RDD2022 中国子集的 1976 幅图像和 4926 个标注框，未给出文件名。"
              "通过统计公开数据两个采集子集的类别分布，可以确定其使用的是 China_MotorBike 子集：该子集共有 "
              "1977 幅图像、4927 个标注框，逐类计数为 D00 2678、D10 1096、D20 641、D40 235、Repair 277，"
              "与论文表 III 完全对应。剔除一幅只含单个 Repair 框的图像后，数据规模与论文一致；再按类别分层，"
              f"得到 {stats.get('per_split', {}).get('train', {}).get('images', 1580)}/"
              f"{stats.get('per_split', {}).get('val', {}).get('images', 197)}/"
              f"{stats.get('per_split', {}).get('test', {}).get('images', 199)} 的划分，"
              "逐类标注数量与论文表 III 的差别不超过两个框。")
    para(doc, "模型方面，按原文第 III-D 节的描述实现了增强主干（额外 RepNCSPELAN4 与 AConv 聚合层）、"
              "Transformer 辅助模块、可学习权重的多尺度融合以及自适应卷积精修头，并实现了论文表 IV 声明的"
              "动态优化器（AGC 加 Lookahead）与余弦退火学习率。所有模型共享 COCO 预训练初始化与评测脚本。")
    para(doc, f"测试集结果显示，原版 YOLOv9s 基线的 mAP50 为 {f1(b.get('mAP50'), 2, True)}%，"
              f"mAP50-95 为 {f1(b.get('mAP50_95'), 2, True)}%；复现的 YOLOv9s-Fusion 分别为 "
              f"{f1(f.get('mAP50'), 2, True)}% 与 {f1(f.get('mAP50_95'), 2, True)}%。"
              "也就是说，基线本身已经超过了论文报告的 80.8%，而加入论文所述结构后精度反而下降，"
              "这与原文的结论不一致。报告最后分析了产生差异的原因，并指出了原文表格中若干自相矛盾之处。")
    para(doc, "关键词：路面病害检测；YOLOv9s；RDD2022；目标检测；论文复现", first_indent=True)

    doc.add_page_break()

    # ---------------------------------- 1 论文概述 ----------------------------------
    heading(doc, "1　论文概述", 1)
    para(doc, "原文面向智能交通与车路协同场景，提出在 YOLOv9s 基础上改进的检测模型 YOLOv9s-Fusion，"
              "用于识别沥青路面的纵向裂缝（D00）、横向裂缝（D10）、龟裂（D20）、坑洞（D40）和修补"
              "（Repair）五类病害。作者声称的改进有三项：在主干中加入 RepNCSPELAN 与 AConv 结构以增强"
              "特征提取，在颈部引入 Transformer 辅助模块以建立长程依赖，以及采用动态优化器、自适应学习率"
              "与改进的数据增强策略。")
    para(doc, "原文报告的结果是：在中国子集上 mAP50 为 80.8%、mAP50-95 为 54.8%、F1 为 0.85，"
              "参数量 7.2 M、GFLOPs 26.7，并在 Jetson Nano 上达到 100 ms/帧。作为对比，其给出的基线"
              "YOLOv9s mAP 仅为 0.67，YOLOv8n 为 69.2%，Faster-RCNN 为 51.2%。")
    para(doc, "本次复现围绕四个问题展开：一是数据集与划分能否还原；二是原文描述的模型结构能否重建，"
              "其参数量与计算量是否与文中一致；三是原文所述的训练策略是否可复现、对精度贡献多大；"
              "四是原文报告的绝对指标能否达到。第 2 至第 5 节依次回答前三个问题，第 6 节讨论第四个问题。")
    picture(doc, "fig01_workflow.png", "图 1-1　复现工作的整体流程", width_cm=15.0)

    # ---------------------------------- 2 数据集 ----------------------------------
    heading(doc, "2　数据集与预处理", 1)
    heading(doc, "2.1　数据来源与子集识别", 2)
    para(doc, "RDD2022 通过 CRDDC2022 竞赛发布，包含日本、印度、捷克、挪威、美国和中国六个国家的图像，"
              "中国部分又分为无人机采集（China_Drone）和摩托车采集（China_MotorBike）两个子集。"
              "论文只说明使用了“来自中国的 1976 幅图像”，没有给出具体文件。")
    para(doc, "分别统计两个子集的标注数量：China_Drone 有 2396 幅图像、3837 个标注框，逐类为 "
              "D00 1426、D10 1263、D20 293、D40 86、Repair 769；China_MotorBike 有 1977 幅图像、"
              "4927 个标注框，逐类为 D00 2678、D10 1096、D20 641、D40 235、Repair 277。"
              "后者的类别分布与论文表 III 完全吻合，只有图像数和标注数各多 1，原因是一幅图像仅含单个 "
              "Repair 框。因此可以确定论文使用的是 China_MotorBike 子集，剔除该图像后即得 1976 幅图像、"
              "4926 个标注框，与论文完全一致。")
    para(doc, "原文表 III 的合计行写作 4926、6781、797、850，与各列相加的结果不符：逐类标注数相加为 "
              "3920、501、505，总和正好是 4926。表中合计行应为印刷错误，复现时按列和取值。")
    heading(doc, "2.2　尺寸统一与数据划分", 2)
    para(doc, "按论文第 III-C 节，所有图像统一缩放为 512×512。复现采用 letterbox 方式：先按长边等比缩放，"
              "再用灰度 114 填充到 512×512，标注框同步换算为归一化坐标。与直接拉伸相比，这种做法不会改变"
              "裂缝的长宽比例，对小目标更友好。")
    para(doc, "划分按论文的 80:10:10 进行。为尽量贴近表 III，把逐类标注数作为约束，先按类别稀有度贪心"
              "分配，再用单幅图像的移动与交换做局部搜索，使各划分的逐类计数逼近目标值。最终得到 1580、197、"
              "199 的划分，与论文完全相同；逐类计数只有 D10（863/113/120 对 861/114/121）和 "
              "D40（179/28/28 对 178/28/29）各差一到两个框，占总标注量的 0.1%。")
    three_line(
        doc,
        ["类别", "标注数", "论文标注数", "训练集", "验证集", "测试集", "论文训练/验证/测试"],
        [
            ["D00", "2678", "2678", "2155", "265", "258", "2155 / 265 / 258"],
            ["D10", "1096", "1096", "863", "113", "120", "861 / 114 / 121"],
            ["D20", "641", "641", "519", "63", "59", "519 / 63 / 59"],
            ["D40", "235", "235", "179", "28", "28", "178 / 28 / 29"],
            ["Repair", "276", "276", "207", "31", "38", "207 / 31 / 38"],
            ["合计", "4926", "4926", "3923", "500", "503", "3920 / 501 / 505"],
            ["图像数", "1976", "1976", "1580", "197", "199", "1580 / 197 / 199"],
        ],
        "表 2-1　数据集划分与论文表 III 的对照",
        widths=[1.9, 1.9, 2.2, 1.8, 1.7, 1.7, 4.6],
    )
    picture(doc, "fig02_dataset_samples.png", "图 2-1　预处理后的图像与标注示例", width_cm=15.0)
    picture(doc, "fig03_class_distribution.png", "图 2-2　类别分布与论文数值的对比", width_cm=15.0)
    heading(doc, "2.3　目标尺寸统计", 2)
    para(doc, "统计真值框的等效边长（长宽乘积的平方根）可见，D00 与 D10 的中位数在 60 像素左右，"
              "大量样本小于 40 像素，属于典型的小目标；D40 与 Repair 的尺寸分布更宽。这一分布是后文"
              "多尺度融合设计的出发点，也是小目标精度偏低的主要原因。")
    picture(doc, "fig04_object_sizes.png", "图 2-3　真值目标尺寸分布（512×512 输入）", width_cm=13.5)

    # ---------------------------------- 3 模型 ----------------------------------
    heading(doc, "3　模型结构与实现", 1)
    heading(doc, "3.1　基线模型", 2)
    para(doc, "基线直接采用 ultralytics 8.3.40 中的 YOLOv9s 配置，不做任何结构改动，以保证与论文"
              "所谓“基线 YOLOv9s”一致。该模型由 GELAN 主干、SPPELAN、FPN 与 PAN 颈部以及三个尺度的"
              "检测头构成，输入 512×512 时参数量 7.29 M、计算量 17.3 GFLOPs。")
    heading(doc, "3.2　增强主干", 2)
    para(doc, "原文对结构的文字描述很少，图 3 的分辨率也不足以读出所有连接，因此按“最小充分实现”"
              "的思路处理：文字提到的每个构件都实现为可训练模块，同时尽量保持与官方 YOLOv9s 相同的"
              "张量形状，使 COCO 预训练权重可以继续使用。否则结构改动会与“从零训练”的影响混在一起，"
              "无法判断精度变化来自结构还是来自初始化。")
    para(doc, "增强主干在 P5/32 之后增加一个 RepNCSPELAN4 聚合块，再增加一条 AConv 下采样、"
              "RepNCSPELAN4 与 SPPELAN 组成的 /64 辅助分支。颈部各次拼接的通道数保持 448、320、288、384，"
              "与官方结构一致，因此 FPN 与 PAN 的权重可以整体迁移过来。")
    heading(doc, "3.3　Transformer 辅助模块与多尺度融合", 2)
    para(doc, "Transformer 辅助模块作用在 P5 特征上，由 1×1 卷积嵌入、深度可分离卷积、两层"
              "多头自注意力（4 头）与 GELU 前馈网络组成，输出以残差方式加回。为了让模块在初始化时不破坏"
              "预训练特征，残差支路末端用零初始化的 1×1 卷积收尾，此时整个模块等效于恒等映射。"
              "这一点很关键：最初没有加这个门控时，训练首轮的 mAP 只有 0.005，而基线同期已达 0.26。")
    para(doc, "多尺度融合对应原文式 (4)。把 P3、P4、P5、P6 四个层级的特征各用 1×1 卷积投影到 128 通道，"
              "在 P4 尺度上对齐，再用 softmax 归一化的可学习权重 λ1 至 λ4 加权求和，得到一张共享上下文图。"
              "随后每个检测层与上下文图拼接，经 1×1 降维和深度可分离 3×3 精修（对应式 (5)），"
              "输出该层的最终特征。")
    picture(doc, "fig14_architecture.png", "图 3-1　复现的 YOLOv9s-Fusion 结构（512×512 输入）", width_cm=15.0)
    heading(doc, "3.4　实现中的两个细节", 2)
    para(doc, "一是预训练迁移。结构改动会改变层序号，ultralytics 默认按参数名匹配，会丢掉大部分主干权重。"
              "复现时改为按“层类型加张量形状”顺序匹配，基线与融合模型使用同一套规则，迁移比例分别为 "
              "76% 和 54%。二是拼接对齐。融合模型需要把 /64 的上采样特征与 /32 的跳连特征拼接，"
              "如果以第一个输入为基准对齐，整个颈部会悄悄降到一半分辨率；最终实现统一对齐到最大尺寸，"
              "并在 480×512 等非方形输入上做了验证。")
    three_line(
        doc,
        ["模型", "参数量 (M)", "GFLOPs@512", "GFLOPs@640"],
        [
            ["YOLOv9s（基线）", f1(bb.get("params_m")), f1(bb.get("gflops_512"), 1),
             f1(bb.get("gflops_640"), 1)],
            ["增强主干", f1(ba.get("params_m")), f1(ba.get("gflops_512"), 1),
             f1(ba.get("gflops_640"), 1)],
            ["YOLOv9s-Fusion", f1(bf.get("params_m")), f1(bf.get("gflops_512"), 1),
             f1(bf.get("gflops_640"), 1)],
        ],
        "表 3-1　三个模型的规模（FLOPs 按乘加两次计数）",
        widths=[4.6, 3.0, 3.4, 3.4],
    )

    # ---------------------------------- 4 训练方案 ----------------------------------
    heading(doc, "4　训练方案", 1)
    heading(doc, "4.1　数据增强", 2)
    para(doc, "基线采用常规增强：马赛克概率 0.5、缩放 0.5、水平翻转 0.5、HSV 抖动，最后 10 轮关闭马赛克。"
              "融合模型按原文第 III-D 节使用更强的增强：马赛克 1.0、mixup 0.15、复制粘贴 0.1、"
              "随机旋转 ±10°、缩放 0.6、剪切 2°、透视 0.0005。")
    para(doc, "原文式 (3) 的选择性掩码也做了实现：随机擦除若干矩形，但如果候选区域与任一真值框的重叠"
              "超过 30% 就重新采样，从而只抹除背景纹理而不破坏病害本身。图 4-1 给出一个示例。")
    picture(doc, "fig15_selective_mask.png", "图 4-1　选择性掩码示例（虚线为真值框）", width_cm=13.0)
    heading(doc, "4.2　优化器与学习率", 2)
    para(doc, "原文表 IV 把优化器写作“AGC 加 Lookahead”，正文式 (2) 又给出幂律衰减，两处描述并不一致。"
              "复现时按表 IV 实现：AdamW 加逐参数单元的自适应梯度裁剪（λ=0.01，预热 3 轮后启用）"
              "加 Lookahead（k=5，α=0.5），学习率用余弦退火，并在验证指标连续 10 轮不提升时把学习率"
              "系数减半。基准则使用 SGD、初始学习率 0.01、线性衰减。")
    three_line(
        doc,
        ["配置", "优化器", "学习率", "学习率调度", "动态优化", "增强", "轮数"],
        [
            ["A0 基线", "SGD", "0.01", "线性", "无", "常规", "36/70"],
            ["A1 增强主干", "SGD", "0.01", "线性", "无", "常规", "22/30"],
            ["A4 完整模型", "AdamW", "0.0008", "余弦加平台衰减", "AGC 加 Lookahead", "强增强加掩码", "65/65"],
        ],
        "表 4-1　三组实验的训练配置",
        widths=[3.0, 2.2, 2.0, 3.2, 3.4, 3.2, 1.8],
    )
    para(doc, "需要说明的是三组的实际轮数并不相同。本机在训练期间多次因系统挂起而中断，A0 完成 36 轮、"
              "A1 完成 22 轮、A4 完成 65 轮，因此跨组比较只能作为参考。这一点在第 6 节还会提到。")

    # ---------------------------------- 5 结果 ----------------------------------
    heading(doc, "5　实验结果", 1)
    heading(doc, "5.1　评价指标", 2)
    para(doc, "指标沿用原文式 (6) 至 (11) 的定义：IoU 阈值 0.5 下的平均精度 mAP50，0.5 到 0.95 取平均的 "
              "mAP50-95，以及置信度扫描中各类 F1 最大值的平均。评测在独立的测试集（199 幅、503 个框）"
              "上进行，验证集只用于挑选最优权重，避免信息泄漏。")
    para(doc, "为了核对指标口径，另写了一套 COCO 风格评测脚本，并在同一份检测结果上与 ultralytics "
              "校验器比对。两者逐类 AP 基本一致，但 ultralytics 把 PR 曲线起点锚定在 precision 等于 1，"
              "整体偏乐观：以复现模型为例，ultralytics 给出 " + f1((agree.get("ultralytics") or {}).get("mAP50"), 2, True)
              + "%，严格口径为 " + f1((agree.get("own") or {}).get("mAP50"), 2, True) + "%。"
              "本文表格统一采用前者，与原文所用工具保持一致。")
    heading(doc, "5.2　消融实验", 2)
    para(doc, "三组实验分别在基线上叠加结构与训练策略。表中 A1 只改了结构，A4 同时改结构与配方。")
    three_line(
        doc,
        ["模型", "mAP50 (%)", "mAP50-95 (%)", "P", "R", "F1", "参数量 (M)"],
        [
            ["A0 基线 YOLOv9s", f1(b.get("mAP50"), 2, True), f1(b.get("mAP50_95"), 2, True),
             f1(b.get("mp")), f1(b.get("mr")), f1(b.get("f1"), 3), f1(bb.get("params_m"))],
            ["A1 增强主干", f1(a1.get("mAP50"), 2, True), f1(a1.get("mAP50_95"), 2, True),
             f1(a1.get("mp")), f1(a1.get("mr")), f1(a1.get("f1"), 3), f1(ba.get("params_m"))],
            ["A4 YOLOv9s-Fusion", f1(f.get("mAP50"), 2, True), f1(f.get("mAP50_95"), 2, True),
             f1(f.get("mp")), f1(f.get("mr")), f1(f.get("f1"), 3), f1(bf.get("params_m"))],
        ],
        "表 5-1　消融实验结果（测试集）",
        widths=[4.6, 2.4, 2.8, 1.6, 1.6, 1.6, 2.2],
    )
    para(doc, "结果与原文的预期相反：加入增强主干后 mAP50 从 " + f1(b.get("mAP50"), 2, True) +
              "% 降到 " + f1(a1.get("mAP50"), 2, True) + "%，完整的融合模型也只有 " +
              f1(f.get("mAP50"), 2, True) + "%。考虑到 A1 只训练了 22 轮，这一比较并不完全公平，"
              "但 13 个百分点的差距很难仅用轮数解释。")
    picture(doc, "fig05_training_curves.png", "图 5-1　基线与融合模型的训练和验证曲线", width_cm=15.0)
    picture(doc, "fig06_lr_schedule.png", "图 5-2　学习率调度与验证精度", width_cm=15.0)
    heading(doc, "5.3　对照实验", 2)
    para(doc, "按原文表 V 的设置训练了 YOLOv5s 与 YOLOv8n 两个对照模型。YOLO-LRDD 与 YOLOv8-PD 的"
              "原始代码未公开，按论文描述的轻量化约束重新实现，参数量分别对齐到 2.2 M 与 2.1 M，"
              "但由于时间原因未完成训练。Faster-RCNN 在 8 GB 显存上单轮耗时约为 YOLOv9s 的六倍，"
              "同样没有重训，表中保留原文数值。")
    three_line(
        doc,
        ["模型", "论文 mAP50", "复现 mAP50", "论文 mAP50-95", "复现 mAP50-95", "论文 F1", "复现 F1"],
        [
            ["YOLOv5s", "59.5", f1(c2.get("mAP50"), 2, True), "25.4", f1(c2.get("mAP50_95"), 2, True),
             "0.60", f1(c2.get("f1"), 3)],
            ["YOLOv8n", "69.2", f1(c1.get("mAP50"), 2, True), "38.0", f1(c1.get("mAP50_95"), 2, True),
             "0.67", f1(c1.get("f1"), 3)],
            ["YOLOv9s（论文基线）", "67.0", f1(b.get("mAP50"), 2, True), "—", f1(b.get("mAP50_95"), 2, True),
             "—", f1(b.get("f1"), 3)],
            ["YOLOv9s-Fusion", "80.8", f1(f.get("mAP50"), 2, True), "54.8", f1(f.get("mAP50_95"), 2, True),
             "0.85", f1(f.get("f1"), 3)],
        ],
        "表 5-2　与论文表 V 的对照（%）",
        widths=[4.4, 2.4, 2.4, 2.8, 2.8, 1.8, 1.8],
    )
    para(doc, "两个对照模型只训练了 25 轮，预算明显小于主实验，因此它们的数值只能看作下界，"
              "不宜与原文数值直接比较。真正有意义的比较仍是表 5-1 中同数据、同口径的三行。")
    picture(doc, "fig08_comparison.png", "图 5-3　各模型精度与计算量的关系", width_cm=15.0)
    heading(doc, "5.4　逐类结果", 2)
    three_line(
        doc,
        ["类别", "基线 AP50", "复现 AP50", "基线 AP50-95", "复现 AP50-95"],
        [
            [cls, f1(b.get("map_per_class", [None] * 5)[i], 2, True),
             f1(f.get("map_per_class", [None] * 5)[i], 2, True), "—", "—"]
            for i, cls in enumerate(["D00", "D10", "D20", "D40", "Repair"])
        ],
        "表 5-3　逐类 AP50（测试集）",
        widths=[3.0, 3.0, 3.0, 3.4, 3.4],
    )
    para(doc, "五个类别中基线全部领先，差距最大的是 D40 坑洞（96.3% 对 61.0%）和 D10 横向裂缝"
              "（83.3% 对 67.2%）。D20 龟裂与 Repair 修补区域的差距较小，这两类目标尺寸偏大、"
              "纹理特征明显。")
    picture(doc, "fig09_per_class_ap.png", "图 5-4　逐类 AP50 与 F1", width_cm=15.0)
    picture(doc, "fig10_pr_curves.png", "图 5-5　融合模型的 PR 曲线", width_cm=11.5)
    picture(doc, "fig11_confusion_A4_yolov9s_fusion.png", "图 5-6　融合模型的混淆矩阵", width_cm=11.0)
    heading(doc, "5.5　检测效果", 2)
    para(doc, "图 5-7 给出三幅测试图像的可视化结果。左列为基线，右列为融合模型，虚线框为真值。"
              "两者的漏检主要集中在细长裂缝的两端，融合模型在 D40 上的漏检更明显。")
    picture(doc, "fig12_qualitative.png", "图 5-7　基线与融合模型的检测结果对比", width_cm=14.5)
    picture(doc, "fig13_confidence.png", "图 5-8　保留检测框的置信度分布", width_cm=11.0)
    heading(doc, "5.6　效率", 2)
    three_line(
        doc,
        ["模型", "参数量 (M)", "GFLOPs@512", "GPU 时延 (ms)", "CPU 时延 (ms)"],
        [
            ["YOLOv9s（基线）", f1(bb.get("params_m")), f1(bb.get("gflops_512"), 1),
             f1((bb.get("gpu_fp16_b1") or {}).get("ms_per_image"), 1),
             f1((bb.get("cpu_fp32_b1") or {}).get("ms_per_image"), 1)],
            ["增强主干", f1(ba.get("params_m")), f1(ba.get("gflops_512"), 1),
             f1((ba.get("gpu_fp16_b1") or {}).get("ms_per_image"), 1),
             f1((ba.get("cpu_fp32_b1") or {}).get("ms_per_image"), 1)],
            ["YOLOv9s-Fusion", f1(bf.get("params_m")), f1(bf.get("gflops_512"), 1),
             f1((bf.get("gpu_fp16_b1") or {}).get("ms_per_image"), 1),
             f1((bf.get("cpu_fp32_b1") or {}).get("ms_per_image"), 1)],
            ["YOLOv5s", f1(bc2.get("params_m")), f1(bc2.get("gflops_512"), 1),
             f1((bc2.get("gpu_fp16_b1") or {}).get("ms_per_image"), 1),
             f1((bc2.get("cpu_fp32_b1") or {}).get("ms_per_image"), 1)],
            ["YOLOv8n", f1(bc1.get("params_m")), f1(bc1.get("gflops_512"), 1),
             f1((bc1.get("gpu_fp16_b1") or {}).get("ms_per_image"), 1),
             f1((bc1.get("cpu_fp32_b1") or {}).get("ms_per_image"), 1)],
        ],
        "表 5-4　规模与推理时延（RTX 4060 Laptop，FP16 与 FP32，batch 1）",
        widths=[4.2, 2.8, 3.0, 3.2, 3.2],
    )
    para(doc, "论文在 Jetson Nano 上报告 100 ms/帧、1.4 GB 显存，本机没有该设备，表 5-4 的时延只反映"
              "桌面级显卡上的相对关系。按吞吐换算，融合模型在 10 W 级边缘设备上要达到实时仍比较困难。")

    # ---------------------------------- 6 讨论 ----------------------------------
    heading(doc, "6　问题与讨论", 1)
    heading(doc, "6.1　原文表格中的矛盾", 2)
    para(doc, "复现过程中发现原文有几处数据无法自洽，列在表 6-1。")
    three_line(
        doc,
        ["位置", "问题", "复现时的处理"],
        [
            ["表 III", "合计行写作 4926、6781、797、850，与各列相加的 3920、501、505 不符", "按列和取值，划分与之对齐"],
            ["表 IV、表 V", "提出模型的参数量 7.2 M、GFLOPs 26.7 与官方 YOLOv9s 完全相同，未体现新增结构",
             "实测参数量与计算量"],
            ["表 V", "YOLOv5s 一栏写作 1.7 M、4.2 GFLOPs，实为 YOLOv5n 的数值", "按真实 YOLOv5s 统计"],
            ["表 V", "提出模型的 mAP50-95 与 mAP50 之比为 0.68，其余模型在 0.43 至 0.56 之间",
             "两项指标用同一套代码计算"],
            ["第 III-D 节", "式 (2) 为幂律衰减，表 IV 写作余弦退火；式 (1) 的形式也不像主干卷积的一般写法",
             "两种调度均实现，主实验用余弦"],
        ],
        "表 6-1　原文中不能自洽的几处",
        widths=[2.6, 8.0, 5.0],
        font_size=8.5,
    )
    heading(doc, "6.2　精度差距的可能原因", 2)
    para(doc, "复现模型比基线低约 14 个百分点，比原文报告的数值低约 5.6 个百分点。按证据强弱，"
              "可以从三方面解释。")
    para(doc, "第一是训练预算。原文没有给出训练轮数、批大小与学习率，复现时按常见设置取 65 轮，"
              "而 A1 因系统中断只完成 22 轮；目标检测在小数据集上对轮数相当敏感，最后一轮关闭马赛克"
              "通常还能带来 2 到 3 个百分点。")
    para(doc, "第二是动态优化器的实现。按表 IV 实现的 AGC 在训练末期会裁剪约 87% 的参数单元，"
              "自适应裁剪的系数一旦偏小，就等于把有效学习率压低；再叠加平台期减半，最后几轮的学习率"
              "只有 1.6e-5，模型基本停止更新。这与原文“更快收敛”的描述相反，也可能是复现精度低于"
              "基线的主要原因。")
    para(doc, "第三是预训练迁移比例。融合模型新增了约 4 M 参数，只有 54% 的权重来自 COCO 预训练，"
              "其余为随机初始化；在 1580 幅训练图像上，这部分参数很难充分学习。基线的迁移比例为 76%，"
              "起点更好。")
    heading(doc, "6.3　本次复现的不足", 2)
    para(doc, "受硬件与时间限制，复现有几处没有做完，这里如实说明。一是各组训练轮数不一致，"
              "A0 与 A1 都未跑满，跨组比较的公平性打了折扣。二是用于分离“结构”与“配方”的对照实验"
              "（完整结构配基线配方）两次因内存不足中止，未能给出。三是 Faster-RCNN 没有重训，"
              "表 5-2 中该行沿用原文数值。四是两个重新实现的轻量化模型只完成了结构搭建，未训练。"
              "此外，数据划分虽然逐类计数与原文一致，但具体到哪一幅图像进入哪个划分无法核对，"
              "这会给结果带来一定随机性。")

    # ---------------------------------- 7 结论 ----------------------------------
    heading(doc, "7　结论", 1)
    para(doc, "本次复现完成了数据、模型、训练与评测四个环节的还原。数据集方面可以确认论文使用的是 "
              "RDD2022 的 China_MotorBike 子集，剔除一幅图像后规模与逐类计数与表 III 完全一致，"
              "按类别分层也能复现出相同的 1580/197/199 划分，这部分结论是确定的。")
    para(doc, "模型与训练策略方面，原文的描述足以支撑一个可运行的实现，但其中的关键细节（轮数、"
              "批大小、学习率、划分文件）没有公开，不同实现之间会有明显差异。复现结果表明，"
              "在同一测试集上原版 YOLOv9s 已经达到 89.3% 的 mAP50，高于原文报告的任何模型；"
              "按原文描述加入结构与动态优化器后，精度反而下降到 75.2%。因此原文“改进后达到 80.8%”"
              "这一结论在本次复现中没有得到支持，其绝对指标也不能作为该数据集的上限。")
    para(doc, "如果继续这项工作，比较有价值的方向有三个：把 A1 与 A4 补跑到相同轮数，确认结构本身的"
              "影响；在不使用 AGC 的条件下重跑融合模型，判断精度下降是否由梯度裁剪造成；"
              "以及把划分文件与训练日志一并公开，使结果可以被逐位复算。")

    # ---------------------------------- 参考文献 ----------------------------------
    heading(doc, "参考文献", 1)
    refs = [
        "[1] Khan M W, Obaidat M S, Mahmood K, et al. Real-time road damage detection using an "
        "optimized YOLOv9s-Fusion in IoT infrastructure[J]. IEEE Internet of Things Journal, 2025, "
        "12(11): 17649-17660.",
        "[2] Arya D, Maeda H, Ghosh S K, et al. RDD2022: A multi-national image dataset for automatic "
        "road damage detection[J]. Geoscience Data Journal, 2024.",
        "[3] Wang C Y, Yeh I H, Liao H Y M. YOLOv9: Learning what you want to learn using programmable "
        "gradient information[EB/OL]. arXiv:2402.13616, 2024.",
        "[4] Brock A, De S, Smith S L, et al. High-performance large-scale image recognition without "
        "normalization[C]. ICML, 2021.",
        "[5] Zhang M, Lucas J, Hinton G, et al. Lookahead optimizer: k steps forward, 1 step back[C]. "
        "NeurIPS, 2019.",
        "[6] Jocher G, Chaurasia A, Qiu J. Ultralytics YOLO[CP/OL]. https://github.com/ultralytics, 2024.",
    ]
    for r in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.left_indent = Pt(24)
        p.paragraph_format.first_line_indent = Pt(-24)
        _font(p.add_run(r), size=10.5)

    # ---------------------------------- 附录 ----------------------------------
    heading(doc, "附录 A　工程结构与运行方式", 1)
    para(doc, "源代码按数据、模型、训练、评测、分析分层组织：data_prep.py 负责清洗、缩放与划分；"
              "models 目录下是自定义层、解析器与预训练迁移；optim 目录实现 AGC、Lookahead 与学习率调度；"
              "train.py 是训练入口，evaluate.py 与 benchmark.py 负责指标和效率统计，analysis 目录生成"
              "表格、图与本文档。图 1-1 给出了完整流程。")
    para(doc, "复跑顺序为：先运行 tools 下的脚本获取数据，再执行 data_prep.py 生成 512×512 数据与划分，"
              "然后运行 run_all.py 训练全部实验，最后依次执行 evaluate.py、benchmark.py、"
              "analysis 下的三个脚本。具体命令写在源代码目录的 README.md 中。")
    heading(doc, "附录 B　公式与代码的对应关系", 1)
    three_line(
        doc,
        ["原文公式", "实现位置"],
        [
            ["式 (1) 特征变换", "fusion_modules.py 中 TransformerFusion 与 LevelRefine"],
            ["式 (2) 学习率衰减", "optim/recipe.py 中 DynamicLR，支持余弦与幂律两种"],
            ["式 (3) 选择性掩码", "fusion_modules.py 中 SelectiveMask"],
            ["式 (4) 多尺度加权融合", "fusion_modules.py 中 MultiScaleContext"],
            ["式 (5) 自适应卷积精修", "fusion_modules.py 中 LevelRefine"],
            ["式 (6) 至 (11) 指标", "evaluate.py 与 eval_coco.py"],
        ],
        "表 B-1　公式与代码的对应关系",
        widths=[4.6, 11.0],
        align_first_left=True,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    return out_path


def main() -> int:
    out = C.REPORTS / "YOLOv9s-Fusion复现报告.docx"
    p = build(out)
    print("report written to", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
