import http.client
import contextlib
import io
import threading
from unittest.mock import patch
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

class LocalDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc=subprocess.Popen([sys.executable,str(ROOT/'server.py'),'--demo','--port','0'],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
        line=cls.proc.stdout.readline()
        cls.port=int(line.rstrip('/\n').rsplit(':',1)[1])
    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate();cls.proc.wait(timeout=10);cls.proc.stdout.close()
    def request(self,method,path,body=None,headers=None):
        conn=http.client.HTTPConnection('127.0.0.1',self.port,timeout=3)
        try:
            conn.request(method,path,body,headers or {})
            res=conn.getresponse();return res.status,dict(res.getheaders()),res.read()
        finally:conn.close()
    def test_actual_cli_and_static(self):
        status,headers,body=self.request('GET','/health')
        self.assertEqual(status,200);self.assertTrue(json.loads(body)['demo'])
        self.assertEqual(headers['Cache-Control'],'no-store')
        self.assertIn("frame-ancestors 'none'",headers['Content-Security-Policy'])
        for path,needle in (('/',b'BERT Lab'),('/app.js',b'Synthetic fixture'),('/style.css',b'--paper')):
            status,_,body=self.request('GET',path);self.assertEqual(status,200);self.assertIn(needle,body)
        for path in ('/vocab.txt','/bert.py','/../bert.py','/model.nemo','/.git/config'):
            self.assertEqual(self.request('GET',path)[0],404)
    def test_demo_explicit_and_validation(self):
        headers={'Content-Type':'application/json'}
        status,_,body=self.request('POST','/predict',json.dumps({'text':'The [MASK] is here.'}),headers)
        value=json.loads(body);self.assertEqual(status,200);self.assertTrue(value['demo']);self.assertEqual(value['device'],'Synthetic fixture (not BERT)')
        self.assertEqual(len(value['predictions']),5);self.assertAlmostEqual(sum(x['probability'] for x in value['predictions']),1)
        self.assertTrue(all(x['token'].startswith('fixture-') for x in value['predictions']))
        for body in [b'{',b'[]',b'{"text":null}',b'{"text":"no mask"}',b'{"text":"[MASK] [MASK]"}',b'{"text":"[MASK]","extra":1}']:
            self.assertEqual(self.request('POST','/predict',body,headers)[0],400)
        self.assertEqual(self.request('POST','/predict','x',{'Content-Type':'text/plain'})[0],415)
        self.assertEqual(self.request('POST','/predict','x'*32769,headers)[0],413)
    def test_host_and_origin(self):
        self.assertEqual(self.request('GET','/health',headers={'Host':'example.invalid'})[0],403)
        headers={'Origin':'http://example.invalid','Content-Type':'application/json'}
        self.assertEqual(self.request('POST','/predict','{"text":"[MASK]"}',headers)[0],403)
        headers['Origin']=f'http://127.0.0.1:{self.port}'
        self.assertEqual(self.request('POST','/predict','{"text":"[MASK]"}',headers)[0],200)
    def test_cli_requires_explicit_files(self):
        result=subprocess.run([sys.executable,str(ROOT/'server.py')],capture_output=True,text=True,timeout=5)
        self.assertNotEqual(result.returncode,0);self.assertIn('Supply --checkpoint and --vocab',result.stderr)

class HandlerPrivacyTests(unittest.TestCase):
    def test_uncaught_handler_error_never_logs_traceback_or_client(self):
        from server import Handler,LocalServer,SyntheticDemo
        def fail(*args):
            raise RuntimeError('synthetic private request marker')
        stderr=io.StringIO()
        with patch.object(Handler,'do_GET',fail),contextlib.redirect_stderr(stderr):
            with LocalServer(('127.0.0.1',0),SyntheticDemo(),'fixture',True) as server:
                worker=threading.Thread(target=server.serve_forever,daemon=True)
                worker.start()
                conn=http.client.HTTPConnection('127.0.0.1',server.server_address[1],timeout=3)
                try:
                    conn.request('GET','/health')
                    with self.assertRaises(http.client.RemoteDisconnected):
                        conn.getresponse()
                finally:
                    conn.close();server.shutdown();worker.join(timeout=3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(stderr.getvalue(),'')


if __name__=='__main__':unittest.main()
