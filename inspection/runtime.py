"""A local station. Each active/shadow pair and its evidence are committed together."""
import io
import sqlite3
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .data import digest, read, test_rows
from .models import frame, load, route

VERDICTS=('good','defective','cannot determine')

def png(img):
    buf=io.BytesIO()
    Image.fromarray(img).save(buf,format='PNG')
    return buf.getvalue()

class Station:
    def __init__(self,home,db=None):
        self.home=Path(home)
        self.manifest=read(self.home/'manifest.json')
        self.rows=test_rows(self.manifest)
        self.models={}
        self.db=sqlite3.connect(db or self.home/'station.db',timeout=60)
        self.db.row_factory=sqlite3.Row
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS release(id INTEGER PRIMARY KEY CHECK(id=1),active TEXT,shadow TEXT,previous TEXT);
        CREATE TABLE IF NOT EXISTS history(at TEXT DEFAULT CURRENT_TIMESTAMP,action TEXT,active TEXT,shadow TEXT);
        CREATE TABLE IF NOT EXISTS inspection(run TEXT,item TEXT,light TEXT,active TEXT,shadow TEXT,
          score REAL,decision TEXT,reason TEXT,shadow_score REAL,shadow_decision TEXT,shadow_reason TEXT,
          original BLOB,heat BLOB,latency REAL,verdict TEXT,PRIMARY KEY(run,item));
        """)

    def model(self,key):
        if key not in self.models:
            model=load(self.home,key)
            if model.meta['manifest']!=self.manifest['hash']:
                raise ValueError("Bundle and station manifests differ")
            self.models[key]=model
        return self.models[key]

    def release(self):
        row=self.db.execute('SELECT * FROM release').fetchone()
        return dict(row) if row else {}

    def configure(self,action,active=None,shadow=None):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            old=self.release()
            previous=old.get('previous')
            if action=='promote':
                if not old.get('shadow'): raise ValueError("No shadow candidate")
                active,shadow,previous=old['shadow'],old['active'],old['active']
            elif action=='rollback':
                if not previous: raise ValueError("No previous release")
                active,shadow,previous=previous,old['active'],None
            elif action=='set':
                if old and active!=old['active']: previous=old['active']
            else: raise ValueError('Unknown release action')
            if not active or shadow==active: raise ValueError("Choose distinct active and shadow bundles")
            self.model(active)
            if shadow: self.model(shadow)
            self.db.execute('INSERT OR REPLACE INTO release VALUES(1,?,?,?)',(active,shadow,previous))
            self.db.execute('INSERT INTO history(action,active,shadow) VALUES(?,?,?)',(action,active,shadow))

    def predict(self,key,raw):
        model=self.model(key)
        img=frame(io.BytesIO(raw),model.meta['size'])
        score,heat=model.score(img)
        if not np.isfinite(score) or not np.isfinite(heat).all(): raise ValueError("Non-finite prediction")
        decision=route(score,model.meta['thresholds'])
        strength=np.clip(heat/max(model.meta['thresholds'][1],1e-6),0,1)[...,None]*.8
        overlay=img[...,None]*(1-strength)+np.array([249,96,42])*strength
        return score,decision,'calibrated score',png(img),png(overlay.astype('uint8'))

    def inspect(self,run,row):
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            existing=self.db.execute('SELECT 1 FROM inspection WHERE run=? AND item=?',(run,row['id'])).fetchone()
            if existing: return False
            rel=self.release()
            if not rel: raise ValueError("Select an active bundle first")
            start=time.perf_counter()
            raw=None
            try:
                raw=(Path(self.manifest['root'])/row['path']).read_bytes()
                if digest(raw)!=row['sha']: raise ValueError("Input checksum changed")
                active=self.predict(rel['active'],raw)
            except (OSError,ValueError,RuntimeError,ImportError) as exc:
                active=(None,'review',str(exc).split(': /')[0],None,None)
            shadow=(None,None,None)
            if rel['shadow']:
                try:
                    if raw is None or digest(raw)!=row['sha']: raise ValueError("Invalid input")
                    shadow=self.predict(rel['shadow'],raw)[:3]
                except (OSError,ValueError,RuntimeError,ImportError) as exc:
                    shadow=(None,'review',str(exc).split(': /')[0])
            self.db.execute("""INSERT INTO inspection(run,item,light,active,shadow,score,decision,reason,
              shadow_score,shadow_decision,shadow_reason,original,heat) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
              (run,row['id'],row['lighting'],rel['active'],rel['shadow'],*active[:3],*shadow,*active[3:]))
        ms=(time.perf_counter()-start)*1000
        with self.db:
            self.db.execute('UPDATE inspection SET latency=? WHERE run=? AND item=?',(ms,run,row['id']))
        return True

    def replay(self,run,limit=None,hz=0):
        done=0
        for row in self.rows:
            if limit is not None and done>=limit: break
            start=time.monotonic()
            if self.inspect(run,row):
                done+=1
                if hz: time.sleep(max(0,1/hz-(time.monotonic()-start)))
        return done

    def verdict(self,run,item,value):
        if value not in VERDICTS: raise ValueError("Unknown verdict")
        with self.db:
            result=self.db.execute("UPDATE inspection SET verdict=? WHERE run=? AND item=? AND decision!='pass' AND verdict IS NULL",(value,run,item))
            if result.rowcount!=1: raise ValueError("Item is not pending review")

    def list(self,run):
        return [dict(r) for r in self.db.execute("""SELECT run,item,light,active,shadow,score,decision,reason,
          shadow_score,shadow_decision,shadow_reason,latency,verdict FROM inspection WHERE run=? ORDER BY rowid""",(run,))]

    def evidence(self,run,item,kind):
        if kind not in ('original','heat'): raise ValueError("Unknown evidence type")
        r=self.db.execute('SELECT original,heat FROM inspection WHERE run=? AND item=?',(run,item)).fetchone()
        return r[kind] if r else None
