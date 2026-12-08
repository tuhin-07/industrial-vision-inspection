import math
import tempfile
from pathlib import Path

import numpy as np

from .data import save
from .runtime import Station
from .viewer import write_viewer

def rate(n,d):
    if not d: return dict(count=n,total=d,rate=None,ci95=None)
    p=n/d
    z=1.96
    center=(p+z*z/(2*d))/(1+z*z/d)
    radius=z*math.sqrt(p*(1-p)/d+z*z/(4*d*d))/(1+z*z/d)
    return dict(count=n,total=d,rate=p,ci95=[max(0,center-radius),min(1,center+radius)])

def summarize(rows):
    bad=[r for r in rows if r['label']=='bad']
    good=[r for r in rows if r['label']=='good']
    recall=rate(sum(r['decision']!='pass' for r in bad),len(bad))
    false=rate(sum(r['decision']!='pass' for r in good),len(good))
    load=None if not good or not bad else .005*recall['rate']+.995*false['rate']
    return dict(recall=recall,false_flags=false,projected_review=load,
                p95_ms=float(np.percentile([r['latency'] for r in rows],95)),
                errors=sum(r['score'] is None for r in rows))

def passes(m):
    return (m['projected_review'] is not None and m['projected_review']<=.05
            and m['recall']['rate']>=.9 and m['p95_ms']<1000 and not m['errors'])

def evaluate(home,keys):
    out=home/'reports'
    out.mkdir(exist_ok=True)
    results={}
    details={}
    shadow_ms=None
    with tempfile.TemporaryDirectory() as tmp:
        s=Station(home,Path(tmp)/'bench.db')
        try:
            byid={r['id']:r for r in s.rows}
            for key in keys:
                s.configure('set',key)
                s.replay(key)
                rows=s.list(key)
                for r in rows:
                    r.update({k:byid[r['item']][k] for k in ('label','mask','path')})
                lights=sorted({r['light'] for r in rows})
                groups={'all':summarize(rows),**{l:summarize([r for r in rows if r['light']==l]) for l in lights}}
                failures=[r for r in rows if (r['decision']=='pass')==(r['label']=='bad') or r['score'] is None]
                for r in failures[:4]:
                    for k in ('original','heat'):
                        data=s.evidence(key,r['item'],k)
                        if data: (out/f"{key}-{r['item']}-{k}.png").write_bytes(data)
                results[key]=groups
                details[key]=rows
            if len(keys)==2:
                s.configure('set',*keys)
                s.replay('paired')
                shadow_ms=float(np.percentile([r['latency'] for r in s.list('paired')],95))
            write_viewer(out,s,details,results)
        finally: s.db.close()
    eligible=[k for k in keys if all(passes(v) for v in results[k].values())]
    chosen=max(eligible,key=lambda k:(results[k]['all']['recall']['rate'],k.startswith('baseline'))) if eligible else None
    kind=s.manifest['kind']
    recommendation=(f"Provisional selection: {chosen}" if chosen else "Hold release; use manual inspection.")
    if kind=='synthetic': recommendation="Fixture simulation only. "+recommendation
    report=dict(kind=kind,manifest=s.manifest['hash'],metrics=results,paired_p95_ms=shadow_ms,
                recommendation=recommendation,items=details)
    save(out/'metrics.json',report)
    lines=['# Inspection benchmark','',f"Data: {kind}. Manifest: {s.manifest['hash']}",'',recommendation,'',
           'Review demand assumes 0.5% prevalence. Intervals are 95% Wilson intervals per image. Related lighting views can be correlated.',
           '', '[Open the visual benchmark report](viewer.html)', '']
    def fraction(m):
        if not m['total']: return 'unavailable'
        a,b=m['ci95']
        return f"{m['count']}/{m['total']} ({a:.0%}–{b:.0%})"
    for k,groups in results.items():
        lines.extend([f'## {k}', '', '| Light | Recall (95% CI) | False flags (95% CI) | Projected reviews / 10k | p95 ms | Errors |', '|---|---|---|---:|---:|---:|'])
        for l,m in groups.items():
            work='unavailable' if m['projected_review'] is None else f"{10000*m['projected_review']:.0f}"
            lines.append(f"| {l} | {fraction(m['recall'])} | {fraction(m['false_flags'])} | {work} | {m['p95_ms']:.1f} | {m['errors']} |")
        slices=[(light,m) for light,m in groups.items() if light!='all' and m['projected_review'] is not None]
        if slices:
            worst=max(slices,key=lambda v:v[1]['projected_review'])
            lines+=['',f"Highest projected workload for {k}: {worst[0]} ({worst[1]['projected_review']:.1%}).",'']
        failures=[r for r in details[k] if (r['decision']=='pass')==(r['label']=='bad') or r['score'] is None]
        for r in failures[:4]:
            name=f"{k}-{r['item']}"
            lines.append(f"- {r['item']} ({r['light']}): expected {r['label']}, routed {r['decision']}. "+
                         (f"[Input]({name}-original.png) · [Heatmap]({name}-heat.png)" if r['score'] is not None else r['reason']))
        lines.append('')
    if shadow_ms is not None:
        lines.append(f"Paired replay p95: {shadow_ms:.1f} ms; active-only p95: {results[keys[0]]['all']['p95_ms']:.1f} ms.")
    (out/'benchmark.md').write_text('\n'.join(lines)+'\n')
    return report
