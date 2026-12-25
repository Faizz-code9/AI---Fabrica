"""Read-only Phase 1 integrity and progress check. Run with --full to rehash all files."""
from collections import Counter,defaultdict
import csv,hashlib,sys
from pathlib import Path
root=Path(__file__).resolve().parent
base=root/'phases'/'phase1'
def rows(name):
    with (base/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check(ok,msg):
    if not ok:raise ValueError(msg)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
expected=(base/'manifest.sha256').read_text().split()[0]
check(digest(base/'manifest.csv')==expected,'Manifest changed. Review before proceeding.')
all_rows=rows('manifest.csv')
required_cols={'image_id','path','source','original_id','source_label','label','status','reason','license','capture','device','group','sha256','phash','near_dup_group','split','size','color_mode','exif_orientation','aspect_ratio','app_quality_warning','integrity','train_weight'}
check(required_cols.issubset(all_rows[0].keys()),f'Missing manifest columns: {sorted(required_cols-set(all_rows[0].keys()))}')
sources={r['source']:r for r in rows('source_register.csv')}
labels=['Denim','Lace','Satin','Velvet','Other']
parts=['train','validation','pilot_test']
pilot=[r for r in all_rows if r['split'] in parts]
check(len({r['path'] for r in all_rows})==len(all_rows),'Repeated file paths')
def resolve_path(rel):
    rel_n=rel.replace('\\','/')
    for cand in (root/rel_n, root/'phases'/rel_n, root/'datasets'/rel_n):
        if cand.is_file():return cand
    return root/rel_n
for r in all_rows:
    p=resolve_path(r['path'])
    check(p.is_file(),r['path'])
    if '--full' in sys.argv:check(digest(p)==r['sha256'],r['path'])
    check(r['source'] in sources,'Missing source')
previous={r['sha256'] for r in all_rows if r['reason'] in ('historical diagnostic','publisher reserve')}
groups={}
weights=Counter()
check(len({r['sha256'] for r in pilot})==len(pilot),'Duplicate bytes in pilot')
for i,r in enumerate(pilot):
    check(r['sha256'] not in previous,'Diagnostic overlap')
    check(r['status']=='pilot' and not r['reason'] and sources[r['source']]['training'].startswith('pilot'),'Unapproved source')
    check(groups.setdefault(r['group'],r['split'])==r['split'],'Group overlap')
    check(not any((int(r['phash'],16)^int(t['phash'],16)).bit_count()<=6 for t in pilot[:i]),'Perceptual conflict')
    if r['split']=='train':weights[r['label']]+=float(r['train_weight'])
check(max(weights.values())-min(weights.values())<.001,'Unbalanced weight totals')
print('Phase 1 v4 | schema-complete pilot + EXIF phone + matched TC7 Other |',len(all_rows),'files audited')
print('Split         '+' '.join(f'{l:>7}' for l in labels)+'   Total   Phone')
for part in parts:
    rs=[r for r in pilot if r['split']==part]
    data=rows(part+'.csv')
    check(data==[{k:r[k] for k in ('path','label','group','train_weight')} for r in rs],'Split export mismatch')
    counts=Counter(r['label'] for r in rs)
    check(set(counts)==set(labels),'Missing label')
    ph=sum(r['capture']=='phone' for r in rs)
    print(f'{part:13} '+' '.join(f'{counts[l]:7}' for l in labels)+f'{len(rs):8}{ph:8}')
print('Pilot files:',len(pilot),'| Disjoint proxy groups:',len(groups),'| Verified phone-EXIF photos in pilot:',sum(r['capture']=='phone' for r in pilot))
non_rgb=sum(r['color_mode']!='RGB' for r in pilot)
non_ori1=sum(r['exif_orientation']!='1' for r in pilot)
ar_hi=sum(float(r['aspect_ratio'])>2.2 for r in pilot)
q_warn=sum(bool(r['app_quality_warning']) for r in pilot)
print(f'Preprocessing flags in pilot: non_RGB={non_rgb}, exif_orient!=1={non_ori1}, aspect>2.2={ar_hi}, app_quality_warning={q_warn}')
print('File hashes verified.' if '--full' in sys.argv else 'For content integrity add --full.')
print('P1.1, P1.3-P1.6: complete (limited pilot v4). P1.2: expanded with Wikimedia EXIF subset; below full scale targets.')
print('Read IMPLEMENTATION_PLAN.md and phases/phase1/DATASET_CARD.md before training.')
