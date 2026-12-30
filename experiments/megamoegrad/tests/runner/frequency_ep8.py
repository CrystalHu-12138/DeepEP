"""Correlate read-only DSMI samples with the ordinary device-time captures."""
import sys
import csv
import json
import statistics as s
from decimal import Decimal
from pathlib import Path
from collections import defaultdict


def by_rank(root):
    freqs=defaultdict(list)
    with (root/"clocks.csv").open() as f:
        for r in csv.DictReader(f):
            mid=(int(r["start_ns"])+int(r["end_ns"]))//2
            freq=int(r["aic_mhz"])
            if freq>0:
                freqs[int(r.get("rank", r["card"]))].append((mid,freq))
    results=[]
    for rank,data in sorted(freqs.items()):
        folder,=(root/'profiles').glob(f'rank{rank:04d}_*')
        path,=folder.rglob('op_summary*.csv')
        with path.open(encoding='utf-8-sig') as f:
            kernels=sorted((int(Decimal(e['Task Start Time(us)'])*1000),int(Decimal(e['Task Duration(us)'])*1000))
                           for e in csv.DictReader(f) if 'mega_moe_grad_impl' in e['Op Name'])
        assert len(kernels)==30
        times=[[v for t,v in data if t0<=t<t0+dur] for t0,dur in kernels]
        print(root.name,rank,[(name,len(flat), s.median(flat) if flat else None,
                               (min(flat),max(flat)) if flat else None)
                              for name,flat in [('6-11',sum(times[5:11],[])),('12-30',sum(times[11:],[]))]])
        results.append(dict(rank=rank, samples=times))
    (root/'frequencies.json').write_text(json.dumps(results,indent=1))


if __name__=='__main__':
    by_rank(Path(sys.argv[1]))
