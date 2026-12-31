"""Item 370 step 1 (2026-12-30): nuclei_from_cellmask_v1 and cell_from_hoechst_v1 on public annotated truth.

Same protocol, frozen spaCR copy, metric code and weights check as item370_rescore/run_370.py (2026-11-10),
imported from there. Fixed before any score was seen:
  * primary run 'default': spacr.model_zoo.benchmark defaults (diameter 30 = native pixels);
  * sensitivity run 'scaled': one diameter per dataset, from object sizes only, same for model and stock:
    HeLaCytoNuc 7.5 (x4: nuclei 14 px vs 49-103 px in training), HPA 120 (x0.25: cells ~310-650 px vs 83-195);
  * HeLaCytoNuc: only the hand-annotated test split; fields whose 8-bit masks reached label 255 are excluded
    for every model (labels ran out: one label covers several objects).
usage: run_370_public.py manifest|infer|score [--limit N] [--out DIR]
"""
import argparse, csv, datetime, glob, json, os, sys, time
from pathlib import Path
sys.path.insert(0, '/media/carruthers/mnt3/claude/item370_rescore')
import run_370 as R
import numpy as np, tifffile
HERE = Path(__file__).resolve().parent
D = Path('/media/carruthers/mnt1/af3/projects/live_cell/datasets/Homo_sapiens/Masks/normal')
HELA = D/'Widefield_unknown_mag/Fluorescence/hela_cytonuc/unpacked/HeLaCytoNuc_test'
HPA = D/'Confocal_unknown_mag/Immunofluorescence/hpa_cellseg/unpacked/hpa_dataset_v2/hpa_dataset_v2'
DIAM = {'default': {'hela': None, 'hpa': None}, 'scaled': {'hela': 7.5, 'hpa': 120.0}}
SETS = [('nuclei_from_cellmask_v1', 'hela'), ('cell_from_hoechst_v1', 'hela'), ('cell_from_hoechst_v1', 'hpa')]

def png(p):
    from PIL import Image
    a = np.asarray(Image.open(p))
    return a if a.ndim == 2 else a[..., :3].max(-1)

def load_input(r):
    a = tifffile.imread(r['input_path'])[..., r['channel']] if r['dataset'] == 'hela' else png(r['input_path'])
    a = np.ascontiguousarray(a)
    if r.get('input_pixels_sha256') and R.arr_sha(a) != r['input_pixels_sha256']:
        raise RuntimeError('input changed ' + r['field'])
    return a

def load_gt(r):
    if r['dataset'] == 'hela':
        return R.relabel(tifffile.imread(r['gt_path']))
    from skimage.draw import polygon
    h, w = r['input_shape']; m = np.zeros((h, w), np.int32); n = 0
    for f in json.load(open(r['gt_path']))['features']:
        g = f['geometry']
        polys = [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']
        n += 1
        for q in polys:
            c = np.asarray(q[0], float)
            rr, cc = polygon(h - c[:, 1], c[:, 0], (h, w))     # Kaibu y axis points up; checked against cell_border_mask
            m[rr, cc] = n
    return R.relabel(m)

def manifest(a):
    recs, skip, seen = [], [], {}
    for key, ds in SETS:
        items = []
        if ds == 'hela':
            ch, sub = (0, 'nuclei_masks') if key.startswith('nuclei') else (2, 'cytoplasm_masks')
            for p in sorted(glob.glob(str(HELA/'images/*.tif'))):
                f = os.path.basename(p)
                mx = [int(tifffile.imread(HELA/s/f).max()) for s in ('nuclei_masks', 'cytoplasm_masks')]
                if max(mx) >= 255:
                    skip.append(dict(model=key, field=f, reason=f'8-bit labels ran out (max {mx})')); continue
                items.append(dict(field='hela_' + f[:-4], input_path=p, channel=ch, gt_path=str(HELA/sub/f), group=f))
        else:
            for p in sorted(glob.glob(str(HPA/'*/*/annotation.json'))):
                q = Path(p).parent
                items.append(dict(field='hpa_' + q.name, input_path=str(q/'nuclei.png'), channel=None, gt_path=p,
                                  group=q.name.split('_')[1]))
        for r in items[:a.limit]:
            r.update(model=key, dataset=ds); x = load_input(r)
            r.update(input_pixels_sha256=R.arr_sha(x), input_shape=list(x.shape), gt_file_sha256=R.sha256_file(r['gt_path']))
            k = (key, r['input_pixels_sha256'])
            if k in seen: skip.append(dict(model=key, field=r['field'], reason='duplicate pixels of ' + seen[k])); continue
            seen[k] = r['field']; g = load_gt(r); s = np.bincount(g.ravel())[1:]
            r.update(n_objects=int(g.max()), median_diam_px=float(2*np.sqrt(np.median(s)/np.pi)) if len(s) else None,
                     gt_pixels_sha256=R.arr_sha(g)); recs.append(r)
    (a.out/'manifest.json').write_text(json.dumps(dict(made=R.now(), fields=recs, skipped=skip, diameters=DIAM), indent=1))
    for key, ds in SETS:
        q = [r for r in recs if (r['model'], r['dataset']) == (key, ds)]
        print(key, ds, len(q), 'fields', sum(r['n_objects'] for r in q), 'objects; median diam', np.median([r['median_diam_px'] for r in q if r['median_diam_px']]))
    print('skipped', skip)

def ppath(a, run, model, r): return a.out/'preds'/run/model/(r['input_pixels_sha256'] + '.tif')

def infer(a):
    import spacr.model_zoo as z, torch
    assert torch.cuda.is_available()
    F = json.loads((a.out/'manifest.json').read_text())['fields']
    W = R.verified_weights(); (a.out/'weights.json').write_text(json.dumps(W, indent=1)); log = {'gpu': torch.cuda.get_device_name(0)}
    for run in DIAM:
        for model in ('nuclei_from_cellmask_v1', 'cell_from_hoechst_v1', 'cpsam_v2'):
            for ds in ('hela', 'hpa'):
                todo = {r['input_pixels_sha256']: r for r in F if r['dataset'] == ds and model in (r['model'], 'cpsam_v2')
                        and not ppath(a, run, model, r).exists()}
                todo = list(todo.values()); d = DIAM[run][ds]; t0 = time.time()
                if not todo: continue
                entry = R.entry_for(model, W); st = {} if d is None else {'diameter': d}
                log[f'{run}/{model}/{ds}'] = {k: str(v) for k, v in z.config_for(entry, st).honoured_parameters().items()}
                for i in range(0, len(todo), 16):
                    c = todo[i:i+16]
                    res = z.benchmark(entry, images=[load_input(r) for r in c], field_names=[r['field'] for r in c], qc=False, settings=st)
                    for r, m in zip(c, res.masks):
                        p = ppath(a, run, model, r); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix('.tmp')
                        tifffile.imwrite(t, np.asarray(m).astype(np.uint32), compression='zlib'); t.replace(p)
                    R.log(f'{run} {model} {ds} {i+len(c)}/{len(todo)} {time.time()-t0:.0f}s')
                (a.out/'infer_log.json').write_text(json.dumps(log, indent=1))

def one(j):
    r, p = j; pr = R.relabel(tifffile.imread(p)); return R.score_field(load_gt(r), pr)

def score(a):
    from multiprocessing import Pool
    M = json.loads((a.out/'manifest.json').read_text()); rows = []; out = {}
    jobs = [(r, run, role, m) for r in M['fields'] for run in DIAM for role, m in (('model', r['model']), ('stock', 'cpsam_v2'))]
    with Pool(a.workers) as P: S = P.map(one, [(r, str(ppath(a, run, m, r))) for r, run, role, m in jobs], chunksize=4)
    for (r, run, role, m), s in zip(jobs, S):
        rows.append(dict(model=r['model'], dataset=r['dataset'], run=run, role=role, field=r['field'], group=r['group'], **s))
    with open(a.out/'per_field.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    table = []
    for key, ds in SETS:
        for run in DIAM:
            t, s = [[x for x in rows if (x['model'], x['dataset'], x['run'], x['role']) == (key, ds, run, q)] for q in ('model', 'stock')]
            T, K = R.pooled(t), R.pooled(s); ci = R.bootstrap(t, s)
            out[f'{key}|{ds}|{run}'] = dict(model=T, stock=K, difference={m: T[m]-K[m] for m in R.METRICS}, ci95=ci)
            for m in R.METRICS:
                c = ci or {q: {m: [None, None]} for q in ('this', 'stock', 'difference')}
                table.append(dict(model=key, dataset=ds, run=run, diameter=DIAM[run][ds] or 30, metric=m, value=T[m], stock=K[m], difference=T[m]-K[m],
                    lo=c['this'][m][0], hi=c['this'][m][1], stock_lo=c['stock'][m][0], stock_hi=c['stock'][m][1],
                    diff_lo=c['difference'][m][0], diff_hi=c['difference'][m][1], fields=T['n_fields'], objects=T['n_objects'],
                    reported=T['n_pred'], stock_reported=K['n_pred']))
    with open(a.out/'scores_long.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    files = ['manifest.json', 'weights.json', 'infer_log.json', 'per_field.csv', 'scores_long.csv']
    (a.out/'receipt.json').write_text(json.dumps(dict(date=str(datetime.date.today()), script=__file__, script_sha256=R.sha256_file(__file__),
        spacr_commit=(R.ROOT/'spacr_src.COMMIT').read_text().strip(), environment=R.env_versions(), protocol=__doc__,
        weights=json.loads((a.out/'weights.json').read_text()), skipped=M['skipped'], diameters=DIAM, results=out,
        files_sha256={f: R.sha256_file(a.out/f) for f in files}, uploaded=False), indent=1))
    for k, v in out.items():
        print(k, 'n', v['model']['n_fields'], v['model']['n_objects'], 'pred', v['model']['n_pred'], v['stock']['n_pred'])
        for m in R.METRICS: print('   %-12s %.3f stock %.3f diff %+.3f' % (m, v['model'][m], v['stock'][m], v['difference'][m]), v['ci95'] and np.round(v['ci95']['difference'][m], 3))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=('manifest', 'infer', 'score')); p.add_argument('--limit', type=int)
    p.add_argument('--out', type=Path, default=HERE/'model_rescore_public_gt_2026-12-30'); p.add_argument('--workers', type=int, default=2)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True); globals()[a.cmd](a)
