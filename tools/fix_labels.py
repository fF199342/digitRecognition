"""标签修复：处理 Git 合并冲突标记与类别 ID 偏移，输出修复日志 CSV。

背景：标签按「先数字1、再2……直到6」的顺序写入，因此同一文件内**行序即类别顺序**，
当某些标注者使用的 classes.txt 类别数不同导致 class_id 整体偏移（如 15~20 或 1~6）时，
可以用 id - min(id) 做确定性映射，而无需逐个重新标注。

用法:
    python tools/fix_labels.py                # 修复 num1to6dataset/labels/test
    python tools/fix_labels.py --dry-run      # 只统计不写文件
"""
import os, csv, argparse
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO.parent
DEFAULT_DIR = ROOT / 'num1to6dataset/labels/test'


def parse_conflict_sides(text):
    """把冲突文件拆成左右两套框，返回 [[(id,x,y,w,h), ...], ...]"""
    sides, cur = [], None
    for ln in text.splitlines():
        if ln.startswith('<<<<<<<'):
            cur = []
        elif ln.startswith('======='):
            if cur is not None:
                sides.append(cur)
            cur = []
        elif ln.startswith('>>>>>>>'):
            if cur is not None:
                sides.append(cur)
            cur = None
        elif cur is not None:
            s = ln.split()
            if len(s) == 5:
                cur.append((int(float(s[0])), *[float(v) for v in s[1:]]))
    return [s for s in sides if s]


def normalize(rows):
    """把一组 (id,x,y,w,h) 的类别 id 归一化到 0~5，返回 (rows2, how)

    规则（按可靠性排序）：
    1) 类别集合恰好是 {0,1,2,3,4,5} → 已规范；
    2) 一行 6 个框但类别体系不对 → 按行序映射为 0~5（行序=数字 1~6 的标注顺序）；
    3) 其余情况 → 整体平移 id-min(id)，并夹紧到 0~5。
    """
    if not rows:
        return rows, 'empty'
    ids = [r[0] for r in rows]
    if sorted(set(ids)) == [0, 1, 2, 3, 4, 5]:
        return rows, 'ok'
    if len(rows) == 6:
        return [(i,) + r[1:] for i, r in enumerate(rows)], 'order'
    lo = min(ids)
    if lo >= 1:
        return [(min(5, r[0] - lo),) + r[1:] for r in rows], f'shift-{lo}'
    return [(min(5, max(0, r[0])),) + r[1:] for r in rows], 'clamp'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(DEFAULT_DIR))
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    d = Path(args.dir)
    log = []
    for f in sorted(os.listdir(d)):
        if not f.endswith('.txt') or f == 'classes.txt':
            continue
        p = d / f
        text = p.read_text(encoding='utf-8', errors='ignore')
        if '<<<<<<<' in text:
            sides = parse_conflict_sides(text)
            rows = max(sides, key=len) if sides else []
            rows, how = normalize(rows)
            how = 'conflict-repair+' + how
        else:
            rows = []
            for ln in text.splitlines():
                s = ln.split()
                if len(s) == 5:
                    rows.append((int(float(s[0])), *[float(v) for v in s[1:]]))
            rows, how = normalize(rows)
        if how not in ('ok', 'empty'):
            log.append([f, how, len(rows)])
            if not args.dry_run:
                with open(p, 'w') as fh:
                    for r in rows:
                        fh.write('%d %.6f %.6f %.6f %.6f\n' % r)
    print(f'{len(log)} 个文件需要修复')
    for row in log[:10]:
        print('  ', row)
    if not args.dry_run and log:
        out = d.parent / 'label_fix_log.csv'
        with open(out, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['file', 'fix', 'boxes'])
            w.writerows(log)
        print('修复日志 ->', out)


if __name__ == '__main__':
    main()
