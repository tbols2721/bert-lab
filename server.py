"""Local-only BERT Lab HTTP entrypoint. Import never loads weights or starts a server."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading

UI = Path(__file__).resolve().parent
FILES={'/':('index.html','text/html'),'/app.js':('app.js','text/javascript'),'/style.css':('style.css','text/css')}


class SyntheticDemo:
    """Explicit UI fixture, not BERT predictions or a trained model."""
    limit=512
    vocab_size=5
    layers=0
    def predict(self,text):
        if not isinstance(text,str) or len(text)>4096 or text.count('[MASK]')!=1:
            raise ValueError('Use exactly one [MASK] and at most 4,096 characters.')
        return [{'token':f'fixture-{i}', 'probability':p} for i,p in enumerate((.4,.25,.2,.1,.05),1)]


class LocalServer(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True
    def __init__(self,address,model,device,demo=False):
        super().__init__(address,Handler)
        self.model=model;self.device=device;self.demo=demo;self.model_lock=threading.Lock()
        self.slots=threading.BoundedSemaphore(8)
        port=self.server_address[1]
        self.hosts={f'127.0.0.1:{port}',f'localhost:{port}'}
    def handle_error(self,request,client_address):
        # ThreadingHTTPServer defaults to a traceback with the client address.
        # Do not disclose prompts, paths or client identity on handler failures.
        return
    def get_request(self):
        sock,address=super().get_request();sock.settimeout(10);return sock,address
    def process_request(self,request,client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request);return
        try:super().process_request(request,client_address)
        except BaseException:self.slots.release();raise
    def process_request_thread(self,request,client_address):
        try:super().process_request_thread(request,client_address)
        finally:self.slots.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        # Never log sentences, request paths, client identity or checkpoint details.
        return
    def reply(self,status,content,mime='application/json'):
        if isinstance(content,dict):content=json.dumps(content,allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers();self.wfile.write(content)
    def local(self):
        hosts=self.headers.get_all('Host',[])
        origins=self.headers.get_all('Origin',[])
        if len(hosts)!=1 or hosts[0] not in self.server.hosts or len(origins)>1 or (origins and origins[0] not in {f'http://{host}' for host in self.server.hosts}):
            self.reply(403,{'error':'Use the local address.'});return False
        return True
    def metadata(self):
        return {'device':self.server.device,'demo':self.server.demo,'vocab_size':self.server.model.vocab_size,'layers':self.server.model.layers,'limit':self.server.model.limit}
    def do_GET(self):
        if not self.local():return
        if self.path=='/health':return self.reply(200,self.metadata())
        if self.path not in FILES:return self.reply(404,{'error':'Unknown path.'})
        name,mime=FILES[self.path];self.reply(200,(UI/name).read_bytes(),mime)
    def do_POST(self):
        if not self.local():return
        if self.path!='/predict':return self.reply(404,{'error':'Unknown path.'})
        if self.headers.get_content_type()!='application/json':return self.reply(415,{'error':'Expected JSON.'})
        length=self.headers.get_all('Content-Length',[])
        if self.headers.get_all('Transfer-Encoding',[]) or len(length)!=1 or not length[0].isascii() or not length[0].isdigit() or len(length[0])>5:
            return self.reply(400,{'error':'Invalid request length.'})
        size=int(length[0])
        if not 0<size<=32768:return self.reply(413,{'error':'Send a single short sentence.'})
        try:
            raw=self.rfile.read(size)
            if len(raw)!=size:return self.reply(400,{'error':'Incomplete request.'})
            data=json.loads(raw)
            if not isinstance(data,dict) or set(data)!= {'text'}:raise ValueError('Expected a sentence in the text field.')
            with self.server.model_lock:results=self.server.model.predict(data['text'])
        except (json.JSONDecodeError,UnicodeDecodeError):return self.reply(400,{'error':'Invalid JSON.'})
        except ValueError as error:return self.reply(400,{'error':str(error)})
        except (socket.timeout,TimeoutError):return self.reply(408,{'error':'Request timed out.'})
        except Exception:return self.reply(500,{'error':'Local inference failed.'})
        self.reply(200,{'predictions':results,**self.metadata()})


def main(argv=None):
    parser=argparse.ArgumentParser(description='Local masked-language-model learning lab')
    parser.add_argument('--demo',action='store_true',help='synthetic UI fixture, not trained inference')
    parser.add_argument('--checkpoint');parser.add_argument('--vocab')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--container-bind',action='store_true',help='bind inside an isolated container with host loopback publication only')
    args=parser.parse_args(argv)
    if not 0<=args.port<=65535:parser.error('Invalid local port.')
    if args.demo:
        if args.checkpoint or args.vocab or args.device!='cpu':parser.error('Demo never uses model files or CUDA.')
        model=SyntheticDemo();device='Synthetic fixture (not BERT)'
    else:
        if not args.checkpoint or not args.vocab:parser.error('Supply --checkpoint and --vocab, or use --demo.')
        from bert import Bert
        model=Bert(args.checkpoint,args.vocab,args.device);device=args.device.upper()
    if args.container_bind: print('Container-only bind enabled: publish host loopback only.',flush=True)
    bind='0.0.0.0' if args.container_bind else '127.0.0.1'
    with LocalServer((bind,args.port),model,device,args.demo) as server:
        print(f'BERT Lab ready at http://127.0.0.1:{server.server_address[1]}/',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass

if __name__=='__main__':main()
