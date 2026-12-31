"""构建实验用数据集：raw（原始标签）与 clean（修复后标签），并生成 train/val/test 划分。
- 图像用软链接复用 num1to6dataset/images/*，不复制
- 标签：raw 原样复制；clean 修复 git 冲突标记与缺失标签
"""
import os, random, shutil, json, csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent      # digitRecognition 仓库
ROOT = REPO.parent                                  # 实验根目录（与 num1to6dataset 同级）
SRC = ROOT / 'num1to6dataset'
WORK = ROOT
SEED = 42
N_TRAIN = 900
N_VAL = 100

img_exts = ('.jpg', '.jpeg', '.png', '.bmp')

def label_stems(d):
    return {Path(f).stem for f in os.listdir(d) if f.endswith('.txt') and f != 'classes.txt'}

def img_stems(d):
    return {Path(f).stem for f in os.listdir(d) if f.lower().endswith(img_exts)}

def parse_valid(path):
    """返回完整合法的行（5 列、数值可解析）；遇到冲突标记返回 None"""
    txt = open(path, encoding='utf-8', errors='ignore').read()
    if '<<<<<<<' in txt or '=======' in txt or '>>>>>>>' in txt:
        return None
    rows = []
    for line in txt.splitlines():
        p = line.split()
        if len(p) != 5:
            return None
        try:
            c = int(float(p[0])); v = [float(x) for x in p[1:]]
        except ValueError:
            return None
        rows.append((c, *v))
    return rows

def repair_conflict(path):
    """从冲突文件中取出两侧版本，选择框数更多的一侧作为修复结果（并记录）"""
    lines = open(path, encoding='utf-8', errors='ignore').read().splitlines()
    sides, cur, name = [], None, None
    for ln in lines:
        if ln.startswith('<<<<<<<'):
            cur, name = [], 'upstream'
        elif ln.startswith('======='):
            if cur is not None:
                sides.append((name, cur)); cur, name = [], 'stash'
        elif ln.startswith('>>>>>>>'):
            if cur is not None:
                sides.append((name, cur)); cur = None
        elif cur is not None:
            cur.append(ln)
    valid = []
    for name, body in sides:
        rows = []
        ok = True
        for ln in body:
            p = ln.split()
            if len(p) != 5:
                ok = False; break
            try:
                rows.append((int(float(p[0])), *[float(x) for x in p[1:]]))
            except ValueError:
                ok = False; break
        if ok and rows:
            valid.append((name, rows))
    if not valid:
        return None, 'unrecoverable'
    valid.sort(key=lambda t: len(t[1]), reverse=True)
    return valid[0][1], f'kept_{valid[0][0]}({len(valid[0][1])}boxes)'

def write_labels(dst, rows):
    with open(dst, 'w') as f:
        for r in rows:
            f.write('%d %.6f %.6f %.6f %.6f\n' % r)

def build():
    random.seed(SEED)
    stats = {'repair': [], 'missing_label': [], 'dropped_test': []}
    tr_imgs = sorted(img_stems(SRC/'images/train'))
    random.shuffle(tr_imgs)
    parts = {'train': tr_imgs[:N_TRAIN], 'val': tr_imgs[N_TRAIN:N_TRAIN+N_VAL]}
    te_imgs = sorted(img_stems(SRC/'images/test'))

    for variant in ('raw', 'clean'):
        d = WORK/f'dataset_{variant}'
        if d.exists():
            shutil.rmtree(d)
        for split in ('train', 'val', 'test'):
            (d/'images'/split).mkdir(parents=True, exist_ok=True)
            (d/'labels'/split).mkdir(parents=True, exist_ok=True)

    def link_img(split, stem, src_split):
        for ext in img_exts:
            p = SRC/f'images/{src_split}'/(stem+ext)
            if p.exists():
                for variant in ('raw', 'clean'):
                    dst = WORK/f'dataset_{variant}'/'images'/split/(stem+ext)
                    if not dst.exists():
                        os.symlink(p.resolve(), dst)
                return True
        return False

    # train / val
    for split, stems in parts.items():
        for stem in stems:
            if not link_img(split, stem, 'train'):
                continue
            src_lab = SRC/'labels/train'/(stem+'.txt')
            if not src_lab.exists():
                continue
            rows = parse_valid(src_lab)
            assert rows is not None, src_lab
            for variant in ('raw', 'clean'):
                write_labels(WORK/f'dataset_{variant}'/'labels'/split/(stem+'.txt'), rows)

    # test: 原始标签（含冲突文件，作为 baseline 的“未清洗”评估集）
    n_test_ok = 0
    for stem in te_imgs:
        src_lab = SRC/'labels/test'/(stem+'.txt')
        ok_img = link_img('test', stem, 'test')
        rows = parse_valid(src_lab) if src_lab.exists() else None
        if rows is None and src_lab.exists():
            rows_fix, how = repair_conflict(src_lab)
            stats['repair'].append({'file': stem+'.txt', 'result': how})
            if rows is None and rows_fix is not None:
                rows = rows_fix
                write_labels(WORK/'dataset_clean'/'labels/test'/(stem+'.txt'), rows)
        elif rows is not None:
            write_labels(WORK/'dataset_clean'/'labels/test'/(stem+'.txt'), rows)
        if rows is None:
            stats['dropped_test'].append(stem+'.txt')
        else:
            write_labels(WORK/'dataset_raw'/'labels/test'/(stem+'.txt'), rows)
            n_test_ok += 1

    for variant in ('raw', 'clean'):
        d = WORK/f'dataset_{variant}'
        (d/'data.yaml').write_text(
            f"path: {d}\ntrain: images/train\nval: images/val\ntest: images/test\n\nnc: 6\n\n"
            "names:\n  0: huoxiang1\n  1: huoxiang2\n  2: huoxiang3\n  3: huoxiang4\n  4: huoxiang5\n  5: huoxiang6\n")
        print(variant, 'train/val/test =',
              len(os.listdir(d/'images/train')), len(os.listdir(d/'images/val')), len(os.listdir(d/'images/test')),
              'labels:', len(os.listdir(d/'labels/test')))
    json.dump(stats, open(WORK/'prepare_stats.json', 'w'), indent=2, ensure_ascii=False)
    print('repair count', len(stats['repair']), 'dropped test', len(stats['dropped_test']))

if __name__ == '__main__':
    build()
