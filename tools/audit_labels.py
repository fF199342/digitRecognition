"""标注质量审计：对比 fork 修复前后 labels/test 的差异，统计缺陷类型与数量，输出 JSON。
用法: python work/audit_labels.py
"""
import os, json, subprocess, collections
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent      # digitRecognition 仓库
ROOT = REPO.parent                                  # 实验根目录（与 num1to6dataset 同级）
REPO = ROOT / 'num1to6dataset'
LAB = REPO / 'labels/test'
IMG = REPO / 'images/test'

def parse(txt):
    """返回 (boxes, has_conflict)"""
    conflict = '<<<<<<<' in txt
    boxes, seen_after = [], None
    for ln in txt.splitlines():
        s = ln.split()
        if ln.startswith('<<<<<<<'): cur = 'up'
        elif ln.startswith('======='): cur = 'stash'
        elif ln.startswith('>>>>>>>'): cur = None
        if len(s) == 5:
            try:
                boxes.append((int(float(s[0])), *[float(v) for v in s[1:]]))
            except ValueError:
                pass
    return boxes, conflict

def head_text(f):
    return subprocess.run(['git', '-C', str(REPO), 'show', f'upstream/main:labels/test/{f}'],
                          capture_output=True, text=True).stdout

files = sorted([f for f in os.listdir(LAB) if f.endswith('.txt') and f != 'classes.txt'])
imgs = {Path(f).stem for f in os.listdir(IMG) if f.lower().endswith(('.jpg', '.jpeg', '.png'))}
stat = collections.Counter()
files_conflict, files_shift, files_neg, files_ok = [], [], [], []
for f in files:
    old, conf = parse(head_text(f))
    new, _ = parse(open(LAB / f).read())
    if conf:
        stat['conflict_files'] += 1; files_conflict.append(f)
    ids = [b[0] for b in old]
    if ids and min(ids) >= 6:
        stat['shifted_files'] += 1; files_shift.append((f, min(ids)))
    if ids and max(ids) > 5:
        stat['oob_files'] += 1; files_neg.append(f)
    stat['old_boxes'] += len(old); stat['new_boxes'] += len(new)
    if not conf and sorted(set(ids)) == [0, 1, 2, 3, 4, 5]:
        files_ok.append(f)

stem_lab = {Path(f).stem for f in files}
out = {
    'test_images': len(imgs),
    'test_label_files': len(files),
    'images_without_label': len(imgs - stem_lab),
    'labels_without_image': len(stem_lab - imgs),
    'conflict_files': stat['conflict_files'],
    'files_with_oob_class': stat['oob_files'],
    'files_with_shifted_class': stat['shifted_files'],
    'correct_class_files(before)': len(files_ok),
    'old_boxes': stat['old_boxes'],
    'new_boxes': stat['new_boxes'],
    'classes_txt_lines': len((IMG / 'classes.txt').read_text().split()),
    'shift_examples': files_shift[:3],
    'conflict_examples': files_conflict[:3],
}
# 修复后分布
cnt = collections.Counter()
for f in files:
    for b in parse(open(LAB / f).read())[0]:
        cnt[b[0]] += 1
out['boxes_after_fix_by_class'] = {str(k): cnt[k] for k in sorted(cnt)}
json.dump(out, open(ROOT / 'work/label_audit.json', 'w'), indent=2, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
