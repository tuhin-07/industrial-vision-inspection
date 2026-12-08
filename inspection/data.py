"""Public AD 2 input adapter and original, reproducible smoke-test images."""
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

def digest(data):
    return hashlib.sha256(data).hexdigest()

def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
    os.replace(f.name, path)

def read(path):
    return json.loads(Path(path).read_text())

def fixtures(root):
    rng = np.random.default_rng(193)
    y, x = np.indices((120, 160))
    for split, count in [('train', 28), ('validation', 48), ('test_public', 48)]:
        for i in range(count):
            bad = split == 'test_public' and i % 4 == 0
            shifted = split == 'test_public' and i >= count // 2
            dx, dy = rng.integers(-2, 3, size=2)
            part = (abs(x-80-dx)<67) & (abs(y-60-dy)<46)
            img = np.where(part, 115+8*np.sin((y-dy)*1.3)+4*np.cos((x-dx)*.4), 34)
            img += rng.normal(0, 2.5, img.shape) + rng.uniform(-3, 3)
            if shifted:
                img += 48*np.exp(-((x-68)/23)**2)*part
            mask = np.zeros(img.shape, dtype=bool)
            if bad:
                px, py = rng.integers(34, 110), rng.integers(30, 80)
                mask = (abs(y-py-.35*(x-px))<1.8) & (abs(x-px)<16)
                img[mask] += 75
            name = f"{i:03d}_{'shift_1' if shifted else 'regular'}.png"
            dest = root/split/('bad' if bad else 'good')/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.uint8(np.clip(img, 0, 255))).save(dest)
            if bad:
                target = root/'test_public'/'ground_truth'/'bad'/name
                target.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(mask.astype('uint8')*255).save(target)

def prepare(path, root, kind='mvtec'):
    root = Path(root).resolve()
    if (root/'sheet_metal').is_dir():
        root = root/'sheet_metal'
    rows, seen = [], {}
    for split in ('train', 'validation', 'test_public'):
        labels = ('good', 'bad') if split == 'test_public' else ('good',)
        for label in labels:
            files = sorted(p for p in (root/split/label).glob('*') if p.suffix.lower() in ('.png','.tif','.tiff','.bmp','.jpg','.jpeg'))
            if not files:
                raise ValueError(f"No images in {root/split/label}")
            for p in files:
                with Image.open(p) as im:
                    size = im.size
                    im.verify()
                h = digest(p.read_bytes())
                if h in seen and seen[h] != split:
                    raise ValueError(f"Duplicate image across splits: {p}")
                seen[h] = split
                mask = None
                mask_hash = None
                if label == 'bad':
                    options = [base/n for base in (root/split/'ground_truth'/'bad',root/'ground_truth'/'bad', root/split/'ground_truth') for n in (p.name,p.stem+'_mask.png',p.stem+'.png')]
                    mask = next((m for m in options if m.is_file()),None)
                    if mask is None:
                        raise ValueError(f"Missing ground truth for {p.name}")
                    with Image.open(mask) as im:
                        if im.size != size:
                            raise ValueError(f"Mask size mismatch: {mask}")
                        im.verify()
                    mask_hash = digest(mask.read_bytes())
                rel = p.relative_to(root).as_posix()
                light = re.search(r'(regular|shift[_-]?\d+)', p.stem.lower())
                rows.append(dict(id=digest(rel.encode())[:16], path=rel, split=split, label=label,
                                 lighting=light.group(1) if light else ('regular' if split!='test_public' else 'unknown'),
                                 sha=h, mask=str(mask.relative_to(root)) if mask else None, mask_sha=mask_hash))
    manifest = dict(kind=kind, root=str(root), items=rows, hash=digest(json.dumps([kind, rows],sort_keys=True).encode()))
    save(path,manifest)
    return manifest

def counts(manifest):
    return dict(sorted(Counter('/'.join([r['split'],r['lighting'],r['label']]) for r in manifest['items']).items()))

def test_rows(m):
    return sorted((r for r in m['items'] if r['split']=='test_public'), key=lambda r:(r['lighting']!='regular',r['lighting'],r['id']))
