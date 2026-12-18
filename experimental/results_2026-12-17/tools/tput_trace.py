"""Summarise a connector trace of one kvcache_benchmark --tput run."""
import sys, collections
def analyse(path, verbose=True):
    N = []; L = {}; S = collections.defaultdict(list); 
    for line in open(path):
        p = line.split()
        if p[0] == 'N': N.append((p[1], int(p[2]), int(p[3]), float(p[5])))
        elif p[0] == 'L': L.setdefault(p[1], (int(p[2]), float(p[3])))
        elif p[0] == 'S': S[p[1]].append((int(p[2]), int(p[3]), int(p[4]), float(p[5])))
    meas = N[-1000:]; prep = N[:-1000]
    kinds = collections.Counter(k for _, k, _, _ in prep)
    out = {'prep_requests': dict(kinds), 'measured': len(meas)}
    nominal_hit = [r for r in meas if r[1] == 0]; nominal_miss = [r for r in meas if r[1] == 1]
    full = sum(1 for r in nominal_hit if L.get(r[0], (0,))[0] == 10240)
    partial = sum(1 for r in nominal_hit if 0 < L.get(r[0], (0,))[0] < 10240)
    none = len(nominal_hit) - full - partial
    ext_tokens = sum(L.get(r[0], (0,))[0] for r in meas)
    out.update(nominal_hit=len(nominal_hit), nominal_miss=len(nominal_miss), real_full_hit=full, partial_hit=partial, hit_turned_miss=none,
               miss_with_external=sum(1 for r in nominal_miss if L.get(r[0], (0,))[0] > 0),
               external_token_fraction=round(ext_tokens / (1000 * 10240), 4))
    ids = {r[0] for r in meas}
    st = [s for rid in ids for s in S.get(rid, [])]
    out.update(store_calls=len(st), store_failed=sum(1 for s in st if s[1] < 0), blocks_stored=sum(max(s[1], 0) for s in st), blocks_evicted=sum(max(s[2], 0) for s in st))
    t0 = min(r[3] for r in meas); tl = [L[r[0]][1] - t0 for r in meas if r[0] in L]
    out['span_first_to_last_schedule_s'] = round(max(tl), 2) if tl else None
    if verbose:
        # timeline: when were requests first scheduled, and what did they get
        buckets = collections.Counter(); hitb = collections.Counter(); missb = collections.Counter()
        span = max(tl) or 1
        for r in meas:
            if r[0] not in L: continue
            b = int((L[r[0]][1] - t0) / span * 9.999)
            buckets[b] += 1
            if L[r[0]][0] == 10240: hitb[b] += 1
            else: missb[b] += 1
        out['timeline_10_slices(scheduled:full_hit:computed)'] = ' '.join(f'{buckets[b]}:{hitb[b]}:{missb[b]}' for b in range(10))
    return out
if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(p.split('/')[-1]); [print(f'   {k}: {v}') for k, v in analyse(p).items()]
