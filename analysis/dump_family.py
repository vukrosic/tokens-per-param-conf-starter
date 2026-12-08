import json, collections, sys
sys.path.insert(0, sys.argv[0].rsplit('/',1)[0])
from explore_lib import load
fix = json.loads(sys.argv[2]); free_extra = sys.argv[3].split(',') if len(sys.argv) > 3 else []
rows = load(sys.argv[1], fix, free_extra)
cells = collections.defaultdict(list)
for k, r in rows:
    cells[(k['d'], k['layers'], k['steps'])].append((k['lr'], r['val_loss'], tuple(k[a] for a in free_extra), r['params'], r['tokens'], r.get('nonemb_params')))
for c in sorted(cells):
    v = sorted(cells[c], key=lambda x: x[1])
    lrs = sorted({x[0] for x in v})
    b = v[0]
    edge = 'EDGE' if b[0] in (lrs[0], lrs[-1]) and len(lrs) > 1 else ''
    print(c, 'n_lr', len(lrs), 'best lr', b[0], b[2], 'loss %.4f' % b[1], 'P', b[3], 'NE', b[5], 'T', b[4], edge)
