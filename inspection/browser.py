"""Loopback-only review console for the offline install."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

from .runtime import Station

def snapshot(s,run):
    return dict(records=s.list(run),release=s.release(),kind=s.manifest['kind'],total=len(s.rows),run=run)

def action(s,req):
    run=req.get('run','walkthrough')
    name=req['action']
    if name=='step': s.replay(run,1)
    elif name=='batch': s.replay(run,12)
    elif name=='verdict': s.verdict(run,req['item'],req['value'])
    elif name in ('promote','rollback'): s.configure(name)
    else: raise ValueError('Invalid action')
    return snapshot(s,run)

def serve(home,port):
    station=Station(home)
    html=Path(__file__).with_name('console.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,body,mime,code=200):
            self.send_response(code)
            self.send_header('Content-Type',mime)
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            url=urlsplit(self.path)
            q=parse_qs(url.query)
            run=q.get('run',['walkthrough'])[0]
            if url.path=='/': return self.reply(html,'text/html; charset=utf-8')
            if url.path=='/state': return self.reply(json.dumps(snapshot(station,run)).encode(),'application/json')
            if url.path in ('/original','/heat'):
                body=station.evidence(run,q.get('item',[''])[0],url.path[1:])
                if body: return self.reply(body,'image/png')
            self.send_error(404)
        def do_POST(self):
            origin=self.headers.get('Origin')
            if (self.path!='/action' or self.headers.get_content_type()!='application/json' or
                self.headers.get('Host')!=f'127.0.0.1:{port}' or (origin and origin!=f'http://127.0.0.1:{port}')):
                return self.send_error(403)
            try:
                length=int(self.headers.get('Content-Length',0))
                if not 0<length<=8192: raise ValueError('Invalid request length')
                result=action(station,json.loads(self.rfile.read(length)))
                self.reply(json.dumps(result).encode(),'application/json')
            except (ValueError,KeyError) as e: self.reply(str(e).encode(),'text/plain',400)
    try:
        with HTTPServer(('127.0.0.1',port),Handler) as server:
            print(f'Inspection station: http://127.0.0.1:{port}',flush=True)
            server.serve_forever()
    finally: station.db.close()
