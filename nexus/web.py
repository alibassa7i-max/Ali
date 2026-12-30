import os,sys,subprocess,json,time,threading,secrets,sqlite3
from pathlib import Path as P
from flask import Flask,request,session,abort,jsonify,send_file
from werkzeug.security import check_password_hash
app=Flask(__name__)
app.config.update(SECRET_KEY=P('secret').read_bytes(),SESSION_COOKIE_SAMESITE='Strict',SESSION_COOKIE_HTTPONLY=True,SESSION_COOKIE_SECURE=os.getenv('HTTPS_ONLY')=='1',MAX_CONTENT_LENGTH=1048576)
guard=threading.Lock()
proc=None
cool=0
def read(name):
    return json.loads(P(name).read_text()) if P(name).exists() else {}
def active():
    return proc is not None and proc.poll() is None
def launch(action):
    global proc
    if active(): abort(409)
    with open('job.log','a') as f:
        proc=subprocess.Popen([sys.executable,'-u','train.py',action],stdout=f,stderr=f)
if P('running').exists() and not P('pause').exists(): launch('train')
with sqlite3.connect('history.db') as db:
    db.execute('CREATE TABLE IF NOT EXISTS messages(room TEXT,q TEXT,a TEXT)')
@app.after_request
def headers(r):
    r.headers['Cache-Control']='no-store'
    r.headers['X-Frame-Options']='DENY'
    r.headers['X-Content-Type-Options']='nosniff'
    return r
@app.get('/')
def home(): return send_file('index.html')
@app.get('/download/<name>')
def download(name):
    if not session.get('ok') or name not in ['best.pt','last.pt','bpe.json']: abort(403)
    if not P(name).exists(): abort(404)
    return send_file(name,as_attachment=True)
@app.post('/api/<action>')
def api(action):
    global cool
    if request.headers.get('X-Nexus')!='1' or not request.is_json: abort(403)
    d=request.json
    if action=='login':
        with guard:
            if time.time()<cool: abort(429)
            cool=time.time()+2
            if not check_password_hash(P('password').read_text().strip(),d['text']): abort(401)
            session.clear()
            session['ok']=True
        return {}
    if not session.get('ok'): abort(401)
    if action=='logout':
        session.clear()
        return {}
    room=str(d.get('room','1'))[:64]
    if action=='state':
        with sqlite3.connect('history.db') as db:
            rooms=[r[0] for r in db.execute('SELECT DISTINCT room FROM messages')]
            rows=db.execute('SELECT q,a FROM messages WHERE room=? ORDER BY rowid DESC LIMIT 30',(room,)).fetchall()[::-1]
        return jsonify(status=read('status.json'),bench=read('bench.json'),busy=active(),error=proc is not None and proc.poll() not in [None,0],files=[p.name for p in P('data').glob('*.txt')],memory=P('memo').read_text() if P('memo').exists() else '',rooms=rooms,rows=rows,saves=[p.name for p in P('.').glob('*.pt')])
    with guard:
        if action=='pause':
            P('pause').touch()
            P('running').unlink(missing_ok=True)
        elif action=='train':
            if active() or not P('bench.json').exists(): abort(409)
            P('pause').unlink(missing_ok=True)
            P('running').touch()
            launch('train')
        elif action=='bench':
            if active(): abort(409)
            P('running').unlink(missing_ok=True)
            launch('bench')
        elif action=='add':
            if active() or len(d['text'].strip())<8: abort(409)
            P('data/'+secrets.token_hex(5)+'.txt').write_text(d['text'])
            P('bench.json').unlink(missing_ok=True)
        elif action=='memo': P('memo').write_text(d['text'][:2000])
        elif action=='chat':
            if not P('best.pt').exists(): abort(409)
            from inference import generate
            q=d['text'].strip()[:500]
            with sqlite3.connect('history.db') as db:
                recent=db.execute('SELECT q,a FROM messages WHERE room=? ORDER BY rowid DESC LIMIT 2',(room,)).fetchall()[::-1]
                a=generate(q,recent)
                db.execute('INSERT INTO messages VALUES(?,?,?)',(room,q,a))
        else: abort(404)
    return {}
