"""Validate official MVTec AD bottle files, write CSV/report and real sample montage."""
import csv
from pathlib import Path
from collections import Counter
from PIL import Image,ImageOps,ImageDraw

ROOT=Path('data/raw/mvtec_ad/bottle')
IMAGE_EXTS={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
CSV_PATH=Path('data/processed/dataset_summary.csv')
REPORTS=[Path('reports/dataset_validation_report.md'),Path('DATASET_VALIDATION_REPORT.md')]
VISUAL=Path('visualization/graphs/dataset_visualization.png')

def files(path): return sorted(p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if path.is_dir() else []

def validate(root=ROOT):
    root=Path(root); expected=['train/good','test/good','ground_truth']
    missing=[str(root/x) for x in expected if not (root/x).is_dir()]
    train=files(root/'train'/'good')
    test_root=root/'test'; mask_root=root/'ground_truth'
    groups=[]
    if test_root.is_dir():
        for cat in sorted(p for p in test_root.iterdir() if p.is_dir()):
            imgs=files(cat); masks=files(mask_root/cat.name)
            if cat.name!='good' and not (mask_root/cat.name).is_dir(): missing.append(str(mask_root/cat.name))
            # MVTec AD names masks as ``<image-stem>_mask.png`` while the
            # corresponding test image is ``<image-stem>.png``.
            mask_by_stem={p.stem[:-5] if p.stem.endswith('_mask') else p.stem:p for p in masks}
            groups.append((cat.name,imgs,mask_by_stem))
    rows=[]; errors=[]; sample_items=[]
    def inspect(split,category,paths,mask_map=None):
        dims=Counter(); ok=0; bad=[]; mask_found=0; mask_missing=0
        for path in paths:
            try:
                with Image.open(path) as im:
                    im.verify()
                with Image.open(path) as im: dim=f'{im.width}x{im.height}'
                dims[dim]+=1;ok+=1
                mask_path=(mask_map or {}).get(path.stem)
                if mask_map is not None:
                    if mask_path:
                        mask_found+=1
                        try:
                            with Image.open(mask_path) as mask: mask.verify()
                            with Image.open(mask_path) as mask:
                                if mask.size != (int(dim.split('x')[0]),int(dim.split('x')[1])): errors.append(f'Mask/image dimensions differ: {mask_path} vs {path}')
                        except Exception as e: errors.append(f'Unreadable mask {mask_path}: {e}')
                    else: mask_missing+=1
            except Exception as e:
                bad.append(path);errors.append(f'Unreadable image {path}: {e}')
        rows.append({'split':split,'category':category,'image_count':len(paths),'readable_count':ok,'unreadable_count':len(bad),'dimensions':'; '.join(f'{k}:{v}' for k,v in sorted(dims.items())),'ground_truth_masks_found':mask_found,'ground_truth_masks_missing':mask_missing})
        if paths: sample_items.append((split,category,paths[0],(mask_map or {}).get(paths[0].stem)))
    inspect('train','good',train)
    for category,imgs,mask_map in groups:
        inspect('test',category,imgs,mask_map if category!='good' else None)
    CSV_PATH.parent.mkdir(parents=True,exist_ok=True)
    with CSV_PATH.open('w',newline='') as f:
        fields=['split','category','image_count','readable_count','unreadable_count','dimensions','ground_truth_masks_found','ground_truth_masks_missing']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    if sample_items: _visualize(sample_items,VISUAL)
    nimages=sum(x['image_count'] for x in rows); nbad=sum(x['unreadable_count'] for x in rows); nmask=sum(x['ground_truth_masks_found'] for x in rows); nmaskmiss=sum(x['ground_truth_masks_missing'] for x in rows)
    complete=not missing and bool(train) and bool(groups) and nbad==0 and nmaskmiss==0 and not errors
    report=['# MVTec AD bottle dataset validation report','',f'- Dataset root: `{root}`',f'- Bottle category directory exists: **{"yes" if root.is_dir() else "no"}**',f'- Validation status: **{"PASS" if complete else "INCOMPLETE / FAIL"}**',f'- Total images found: {nimages}',f'- Training good images: {len(train)}',f'- Test groups: {len(groups)}',f'- Readable image errors: {nbad}',f'- Ground-truth masks found for anomalous test images: {nmask}',f'- Missing corresponding masks among discovered defect images: {nmaskmiss}',f'- Summary CSV: `{CSV_PATH}`',f'- Sample visualization: `{VISUAL if sample_items else "not generated (no real samples available)"}`','']
    report += ['## Diagnosis','']
    if not root.exists():
        report += [f'The expected Bottle category path `{root}` does not exist. `data/raw/` contains no extracted dataset entries, so this is not a detected extra nesting level; there is no alternate dataset directory here to relocate. No image readability, dimension, test-category, or mask-to-image pairing checks can be performed until the official category files are supplied. The zero mask-missing count means no anomalous test images were discovered to pair; it does not mean mask coverage passed.','', '## Corrective action','', 'Download/extract the official MVTec AD Bottle category without renaming files so that `train/good/`, `test/good/`, the official defect folders under `test/`, and corresponding folders under `ground_truth/` are directly beneath `data/raw/mvtec_ad/bottle/`. Do not create these folders manually or move unrelated files into them. Then rerun `python scripts/validate_dataset.py`.','']
    elif missing:
        report += ['The Bottle directory exists but the expected layout is incomplete. Review the missing paths below. Preserve the archive contents and correct only the extraction destination/layout; do not synthesize or rename images or masks.','']
    if missing: report += ['## Missing required folders']+['- `'+m+'`' for m in missing]+['']
    if not train: report += ['No training images were found under `train/good`.','']
    if not groups: report += ['No test category folders were found under `test/`.','']
    if errors: report += ['## Validation errors']+['- '+e for e in errors]+['']
    report+=['## Counts by split and category','', '| Split | Category | Images | Readable | Masks found | Masks missing | Dimensions |','|---|---:|---:|---:|---:|---:|---|']
    report += [f"| {r['split']} | {r['category']} | {r['image_count']} | {r['readable_count']} | {r['ground_truth_masks_found']} | {r['ground_truth_masks_missing']} | {r['dimensions'] or 'n/a'} |" for r in rows]
    report+=['','## Integrity notes','','MVTec AD training images in this category should be defect-free. Test folder names other than `good` are image-level anomalous classes. Pixel masks are expected under `ground_truth/<defect_category>/` and are paired to test images by filename stem. Validation does not alter or fabricate source data.','']
    for path in REPORTS: path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(report))
    return complete

def _visualize(items,out):
    # Pillow-only contact sheet so the visualization does not depend on optional plotting backends.
    thumb=(400,320); cell=(420,390); cols=2; rows=(len(items)+cols-1)//cols
    sheet=Image.new('RGB',(cell[0]*cols,cell[1]*rows),(21,31,42)); draw=ImageDraw.Draw(sheet)
    for i,(split,category,image_path,mask_path) in enumerate(items):
        x=(i%cols)*cell[0]; y=(i//cols)*cell[1]
        with Image.open(image_path) as im: im=ImageOps.contain(im.convert('RGB'),thumb)
        sheet.paste(im,(x+(cell[0]-im.width)//2,y+35))
        draw.text((x+10,y+8),f'{split} / {category}: {image_path.name}',fill='white')
        if mask_path:
            with Image.open(mask_path) as m: m=ImageOps.contain(m.convert('L').convert('RGB'),(120,120))
            sheet.paste(m,(x+cell[0]-m.width-12,y+cell[1]-m.height-12))
            draw.rectangle((x+cell[0]-m.width-14,y+cell[1]-m.height-14,x+cell[0]-10,y+cell[1]-10),outline=(60,220,190),width=2)
            draw.text((x+cell[0]-m.width-75,y+cell[1]-25),'GT mask',fill=(60,220,190))
    out.parent.mkdir(parents=True,exist_ok=True);sheet.save(out)

if __name__=='__main__':
    ok=validate(); print(f'Dataset validation: {"PASS" if ok else "INCOMPLETE / FAIL"}; report: {REPORTS[0]}; summary: {CSV_PATH}')
    if not ok: raise SystemExit(2)
