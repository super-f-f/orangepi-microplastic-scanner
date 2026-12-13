"""把批次目录整理成约定结构（重复执行安全，缺文件就跳过）。

约定结构（见 1201实拍/优化要求.txt）：
    -debug            诊断/标注类图（带框、坐标、局部对比）
    -01原图           逐帧原图 + scan_session.json
    -02拼接-逐行      每行拼成的条（去重 / 坐标）
    -03总图           原图总图 / 本机识别总图 / 对比度总图 / 分割总图
    -04ai数据         JSON、CSV、报告、逐帧位置
    -05师兄软件数据    MicroplasticDetector 等外部软件原始输出
    -数据对比_*.txt    模式自检与三方对比

用法:
    py 流程验证/tools/reorg_batch.py --dir 1201实拍/荧光-1 --modality ir
    py 流程验证/tools/reorg_batch.py --dir 1201实拍/可见光-1 --modality vis
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil

DIRS = ["-debug", "-01原图", "-02拼接-逐行", "-03总图", "-04ai数据", "-05师兄软件数据"]


def move(src, dst):
    if not os.path.exists(src):
        return False
    try:
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    except OSError as exc:
        print("[!] 建不了目录 {}: {}".format(os.path.dirname(dst), exc))
        return False
    if os.path.exists(dst):
        base, ext = os.path.splitext(dst)
        n = 1
        while os.path.exists("{}_{}{}".format(base, n, ext)):
            n += 1
        dst = "{}_{}{}".format(base, n, ext)
    try:
        shutil.move(src, dst)
    except (OSError, shutil.Error) as exc:
        print("[!] 移动失败 {} → {}: {}".format(src, dst, exc))
        return False
    return True


def empty_dirs(root):
    """返回 root 下所有空目录（读不了就当作非空）。"""
    out = []
    for d in glob.glob(os.path.join(root, "**"), recursive=True):
        if not os.path.isdir(d):
            continue
        try:
            if not os.listdir(d):
                out.append(d)
        except OSError:
            continue
    return out


def move_tree(src, dst_dir):
    if not os.path.isdir(src):
        return 0
    n = 0
    for p in sorted(glob.glob(os.path.join(src, "*"))):
        if os.path.isdir(p):
            continue
        if move(p, os.path.join(dst_dir, os.path.basename(p))):
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description="批次目录整理")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--modality", default="ir", choices=["ir", "vis"])
    a = ap.parse_args()
    root = a.dir
    if not os.path.isdir(root):
        print("[x] 目录不存在:", root)
        return 2
    for d in DIRS:
        try:
            os.makedirs(os.path.join(root, d), exist_ok=True)
        except OSError as exc:
            print("[x] 建不了 {}: {}".format(d, exc))
            return 2

    P = lambda *p: os.path.join(root, *p)  # noqa: E731
    # ---- 01 原图 ----
    move_tree(P("01_原图"), P("-01原图"))
    for f in ("01_原图", "02_识别结果", "02_总图", "03_局部对比", "04_表格", "05_报告"):
        pass
    # ---- 02 逐行 ----
    move_tree(P("04_拼接", "逐行"), P("-02拼接-逐行"))

    # ---- 03 总图（只放四类）----
    move(P("04_拼接", "总图", "总拼接_去重.png"), P("-03总图", "原图总图.png"))
    tmp_mark = P("_tmp_模型识别", "总图_模型框.png")
    alt_mark = P("06_模型识别", "总图_模型框.png")
    src_mark = tmp_mark if os.path.exists(tmp_mark) else alt_mark
    move(src_mark, P("-03总图", "本机识别总图.png"))
    tmp_mask = P("_tmp_模型识别", "总图_模型掩膜.png")
    alt_mask = P("06_模型识别", "总图_模型掩膜.png")
    move(tmp_mask if os.path.exists(tmp_mask) else alt_mask, P("-03总图", "本机识别总图_掩膜.png"))
    move(P("02_总图", "荧光_对比度_rel.png"), P("-03总图", "荧光_对比度_rel.png"))
    move(P("_tmp_模型识别", "总图_模型识别.png"), P("-debug", "切片识别_失效对照.png"))
    move(P("06_模型识别", "总图_模型识别.png"), P("-debug", "切片识别_失效对照.png"))
    move(P("02_总图", "重建_掩膜.png"), P("-03总图", "分割总图.png"))
    move(P("02_总图", "重建_掩膜_红框汉字编号.png"), P("-03总图", "分割_红框汉字编号.png"))

    # ---- -debug ----
    for name, new in (
        ("总拼接_坐标.png", "总图_坐标.png"),
        ("重建_合并框.png", "重建_合并框.png"),
        ("重建_合并框_编号.png", "重建_合并框_编号.png"),
        ("重建_红框编号完整图.png", "重建_红框编号完整图.png"),
        ("重建_红框编号_缩略图.png", "重建_红框编号_缩略图.png"),
        ("重建_去重总图.png", "重建_去重总图.png"),
    ):
        move(P("04_拼接", "总图", name), P("-debug", new))
        move(P("02_总图", name), P("-debug", new))
    move_tree(P("03_局部对比"), P("-debug", "局部对比"))
    move_tree(P("_诊断"), P("-debug", "诊断"))

    # ---- -04ai数据 ----
    move_tree(P("02_识别结果_本地"), P("-04ai数据", "本机识别"))
    move_tree(P("02_识别结果"), P("-04ai数据", "板端识别"))
    move(P("04_表格", "重建_目标表.csv"), P("-04ai数据", "重建_目标表.csv"))
    move(P("04_拼接", "逐帧位置.json"), P("-04ai数据", "逐帧位置.json"))
    move(P("04_拼接", "总图", "拼接报告.txt"), P("-04ai数据", "拼接报告.txt"))
    move(P("05_报告", "重建报告.txt"), P("-04ai数据", "重建报告.txt"))
    move(P("_tmp_模型识别", "总图_模型框.csv"), P("-04ai数据", "本机识别总图.csv"))
    move(P("06_模型识别", "总图_模型框.csv"), P("-04ai数据", "本机识别总图.csv"))
    move(P("06_模型识别", "总图_模型识别.csv"), P("-debug", "切片识别_失效明细.csv"))
    move_tree(P("_中间数据"), P("-04ai数据", "板端框表"))

    note = P("-05师兄软件数据", "说明.txt")
    if not os.path.exists(note):
        try:
            with open(note, "w", encoding="utf-8") as fp:
                fp.write(
                    "这里放外部软件（MicroplasticDetector / 师兄程序）对同一批图的原始输出：\n"
                    "截图、导出的 CSV/JSON。原样保存，不改名不覆盖。\n"
                    "板端 vis_seg.om / model3_fluo.om 的输出不算在这里，放 -04ai数据/板端识别。\n"
                )
        except OSError:
            pass

    # 清理空目录
    for d in empty_dirs(root):
        try:
            os.rmdir(d)
        except OSError:
            pass

    print("[i] 整理完成:", os.path.abspath(root))
    try:
        entries = sorted(os.listdir(root))
    except OSError as exc:
        print("[!] 列目录失败:", exc)
        return 0
    for d in entries:
        full = os.path.join(root, d)
        if os.path.isdir(full):
            try:
                n = len(os.listdir(full))
            except OSError:
                n = -1
            print("  {:<18} {}".format(d, n))
        else:
            print("  {}".format(d))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())