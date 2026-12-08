"""Export a readable, offline evaluation artifact with labeled failure examples."""
import base64
import html
import io
from pathlib import Path

from PIL import Image

def picture(raw, caption):
    if not raw:
        return ''
    encoded=base64.b64encode(raw).decode()
    return f'<figure><img src="data:image/png;base64,{encoded}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'

def write_viewer(out,station,details,metrics):
    parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Inspection benchmark</title><style>
    body{font:16px/1.5 'DM Sans',system-ui,sans-serif;color:#203a32;background:#f5f6ef;max-width:1040px;margin:auto;padding:24px}h1{font:2.8rem Georgia,serif;margin:.3em 0}section{padding:12px 0}table{border-collapse:collapse;width:100%;margin:1em 0}td,th{text-align:left;padding:8px;border-bottom:1px solid #bac9ba}.pictures{display:flex;flex-wrap:wrap;gap:12px}figure{margin:12px 0;flex:1;min-width:120px;max-width:320px}img{width:100%;display:block}figcaption,small{color:#4f6458}summary{cursor:pointer;padding:.7em 0}details{border-top:1px solid #cad2c9}</style>
    <h1>Inspection benchmark</h1>''']
    name='Synthetic fixture replay' if station.manifest['kind']=='synthetic' else 'MVTec AD 2 · Sheet Metal'
    parts.append(f'<p>{name} · 0.5% assumed defect rate · 500 reviews available per 10,000 items</p>')
    for key,rows in details.items():
        model=station.model(key).meta
        parts.append(f"<section><h2>{html.escape(key)}</h2><p>{html.escape(model.get('encoder',model.get('backend','')))} · {model['calibration_n']} calibration images</p>")
        parts.append('<table><tr><th>Lighting</th><th>Defects routed</th><th>Good items flagged</th><th>Reviews / 10k</th><th>p95</th></tr>')
        for light,m in metrics[key].items():
            recall,false=m['recall'],m['false_flags']
            demand='—' if m['projected_review'] is None else f"{10000*m['projected_review']:.0f}"
            parts.append(f"<tr><td>{html.escape(light)}</td><td>{recall['count']}/{recall['total']}</td><td>{false['count']}/{false['total']}</td><td>{demand}</td><td>{m['p95_ms']:.1f} ms</td></tr>")
        parts.append('</table>')
        # At most one example per light, truth, and route keeps the artifact portable.
        seen=set()
        for r in rows:
            group=(r['light'],r['label'],r['decision'])
            if group in seen: continue
            seen.add(group)
            parts.append('<details><summary>'+html.escape(' · '.join(group))+'</summary><small>'+html.escape(r['item'])+'</small><div class="pictures">')
            for field,caption in [('original','Input'),('heat','Prediction overlay')]:
                parts.append(picture(station.evidence(key,r['item'],field),caption))
            if r['mask']:
                with Image.open(Path(station.manifest['root'])/r['mask']) as im:
                    im.thumbnail((384,384),Image.Resampling.NEAREST)
                    buf=io.BytesIO()
                    im.save(buf,format='PNG')
                    parts.append(picture(buf.getvalue(),'Ground truth mask'))
            parts.append('</div></details>')
        parts.append('</section>')
    (out/'viewer.html').write_text('\n'.join(parts)+'</html>')
