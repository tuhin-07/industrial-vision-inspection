import os
from pathlib import Path
import sqlite3
import numpy as np
import streamlit as st
from inspection.runtime import Station, VERDICTS

st.set_page_config(page_title="Inspection station",layout="wide")
home=Path(os.environ['INSPECTION_HOME'])
@st.cache_resource
def bundles():
    return {}
s=Station(home)
s.models=bundles()
try:
    st.title("Inspection station")
    st.caption("Synthetic fixtures" if s.manifest['kind']=='synthetic' else "MVTec AD 2 · Sheet Metal")
    run=st.sidebar.text_input("Replay name","walkthrough")
    if st.sidebar.button("Inspect next"): s.replay(run,1)
    if st.sidebar.button("Inspect 12"): s.replay(run,12)
    rows=s.list(run)
    review,diagnostics,evaluation=st.tabs(["Review","Diagnostics","Evaluation"])
    with review:
        pending=sorted((r for r in rows if r['decision']!='pass' and not r['verdict']),key=lambda r:r['decision']!='priority review')
        st.write(f"{len(rows)} inspected · {len(pending)} pending")
        source=st.radio("Show",["Pending","History"],horizontal=True)
        options=pending if source=="Pending" else rows[::-1]
        if options:
            r=st.selectbox("Inspection",options,format_func=lambda r:r['item']+' · '+r['decision'])
            st.write(r['reason'],r['active'],r['score'])
            for col,k in zip(st.columns(2),('original','heat')):
                image=s.evidence(run,r['item'],k)
                if image: col.image(image,caption=k)
            if r['decision']!='pass' and r['verdict'] is None:
                verdict=st.radio("Verdict",VERDICTS,horizontal=True)
                if st.button("Save verdict"):
                    s.verdict(run,r['item'],verdict)
                    st.rerun()
            elif r['verdict']: st.write("Verdict",r['verdict'])
        else: st.info("No inspections in this view.")
    with diagnostics:
        rel=s.release()
        st.json(rel)
        st.write("Errors",sum(r['score'] is None for r in rows))
        st.write("Shadow disagreements",sum(bool(r['shadow'] and r['decision']!=r['shadow_decision']) for r in rows))
        times=[r['latency'] for r in rows if r['latency'] is not None]
        if times: st.metric("p95 processing latency",f"{np.percentile(times,95):.1f} ms")
        if st.button("Promote shadow",disabled=not rel['shadow']):
            s.configure('promote'); st.rerun()
        if st.button("Roll back",disabled=not rel['previous']):
            s.configure('rollback'); st.rerun()
    with evaluation:
        report=home/'reports'/'metrics.json'
        if report.exists():
            from inspection.data import read
            st.write(read(report)['recommendation'])
            st.json(read(report)['metrics'],expanded=False)
        else: st.caption("Run inspectctl evaluate to generate the benchmark.")
        r=st.selectbox("Labeled test image",s.rows,format_func=lambda r:r['id'])
        st.write(r['lighting'],r['label'])
        for col,k in zip(st.columns(2),('path','mask')):
            if r[k]: col.image(str(Path(s.manifest['root'])/r[k]),caption=k)
finally:
    s.db.close()
