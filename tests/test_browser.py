import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inspection.browser import serve
from inspection.data import fixtures, prepare
from inspection.models import train
from inspection.runtime import Station

class MemorySocket:
    def __init__(self,request):
        self.request=request
        self.reply=b''

    def makefile(self,*args):
        return io.BytesIO(self.request)

    def sendall(self,data):
        self.reply+=data

class BrowserTest(unittest.TestCase):
    def test_actual_http_handler(self):
        # Exercise handlers, persistence, and evidence without opening a TCP port.
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            fixtures(home/'images')
            manifest=prepare(home/'manifest.json',home/'images','synthetic')
            station=Station(home)
            station.configure('set',train(home,manifest,'baseline'))
            station.db.close()
            def handle():
                handler=server.call_args.args[1]
                def request(method,path,body=b''):
                    message=(f'{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:8501\r\n'
                             f'Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n').encode()+body
                    sock=MemorySocket(message)
                    handler(sock,('127.0.0.1',1),None)
                    head,payload=sock.reply.split(b'\r\n\r\n',1)
                    self.assertIn(b'200 OK',head)
                    return payload
                self.assertIn(b'Inspection station',request('GET','/'))
                payload=json.loads(request('POST','/action',b'{"action":"step","run":"browser"}'))
                item=payload['records'][0]['item']
                self.assertTrue(request('GET',f'/heat?run=browser&item={item}').startswith(b'\x89PNG'))
                self.assertEqual(len(json.loads(request('GET','/state?run=browser'))['records']),1)
            with patch('inspection.browser.HTTPServer') as server:
                server.return_value.__enter__.return_value.serve_forever.side_effect=handle
                serve(home,8501)
