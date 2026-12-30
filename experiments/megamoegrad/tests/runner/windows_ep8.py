"""Keep formal EP8 results intact and compare early vs late steps within each capture."""
import json
from pathlib import Path
from statistics import median
from collections import Counter
import sys


def diagnose(d):
    analysis = json.loads((d/'analysis.json').read_text())
    perf = json.loads((d/'perf.json').read_text())['timing']['round_max_us']
    parts = {}
    for name, interval in (('6-11',slice(0,6)), ('12-30',slice(6,25))):
        groups = [x[interval] for x in analysis['workers']]
        worst = [max(g, key=lambda r:r['arrival_us']) for g in zip(*groups)]
        def val(row, role, *stages):
            return sum(row['average_us'][role].get(k,0) for k in stages)
        def metrics(r):
            return dict(arrival=r["arrival_us"], tail=r["tail_us"],
                        dgrad=val(r,"AIC","DownDgrad","GateUpDgrad"),
                        wgrad=val(r,"AIC","DownWgrad","GateUpWgrad"),
                        local=val(r,"AIC","DgradDone","LocalDwDone"),
                        weights=val(r,"AIV0","PackW1","PackW2"),
                        vec=val(r,"AIV0","ActivationGrad","GradDot","PackZ","PackZTokens"),
                        get=val(r,"AIV1","GetPair"),
                        inp=val(r,"AIV1","PackXTokens","PackDyTokens","PackDy"),
                        dx=val(r,"AIV1","UrmaDx","DxPrepare","DxSubmit","DxCastStage","DxPostStage","PutDp"),
                        dw=val(r,"AIV1","UrmaDwQuiet","UrmaDw1","UrmaDw2"))
        def group(rows):
            measures=[metrics(r) for r in rows]
            return {k:round(median(r[k] for r in measures),1) for k in measures[0]}
        parts[name]=dict(perf=round(median(perf[interval]),1),slow=Counter(r['rank'] for r in worst),
                         critical=group(worst),ranks=[group(g) for g in groups])
        print(d.name,name,parts[name]['perf'],parts[name]['critical'])
    (d/'windows.json').write_text(json.dumps(parts,indent=1))


if __name__=='__main__':
    for path in sys.argv[1:]:
        diagnose(Path(path))
