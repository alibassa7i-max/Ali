import os,sys,math,time,json,random,fcntl,signal,psutil,platform
from pathlib import Path as P
from model import *
from corpus import prepare,digest
torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
torch.set_num_interop_threads(1)
lock=P('train.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def write(name,data):
    p=P(name+'.tmp')
    p.write_text(json.dumps(data,ensure_ascii=False))
    p.replace(name)
def save(name,data):
    torch.save(data,name+'.tmp')
    P(name+'.tmp').replace(name)
def report(**kw):
    kw.update(cpu=psutil.cpu_percent(),ram=round(psutil.Process().memory_info().rss/2**20),available=round(psutil.virtual_memory().available/2**20))
    write('status.json',kw)
    n=int(kw.get('pct',0)/5)
    print('['+'='*n+' '*(20-n)+']',kw,flush=True)
mode=sys.argv[1]
assert mode in ('bench','train')
if psutil.virtual_memory().available<2*2**30 or psutil.disk_usage('.').free<2*2**30:
    raise SystemExit('Moins de 2 Gio disponibles en RAM ou sur disque')
torch.manual_seed(42)
tok,x,y,key=prepare()
v=tok.get_vocab_size()
assert v<=V and min(len(x),len(y))>T
x,y=torch.tensor(x),torch.tensor(y)
model=Nexus(v)
opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.05,foreach=False)
B=2
blocks=(len(x)-1)//T
steps=math.ceil(blocks/B)
total=3*steps
fingerprint=digest(key+platform.node()+str(torch.get_num_threads())+torch.__version__+P('model.py').read_text()+P('train.py').read_text())
print('Paramètres',model.count,'Vocabulaire',v,'Train',len(x),'Validation',len(y),'Threads',torch.get_num_threads(),flush=True)
def loss(batch):
    logits=model(batch[:,:-1])
    return F.cross_entropy(logits.flatten(0,1),batch[:,1:].reshape(-1))
def step(batch):
    opt.zero_grad(set_to_none=True)
    l=loss(batch)
    l.backward()
    nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return round(l.item(),5)
@torch.no_grad()
def evaluate():
    model.eval()
    scores=[loss(y[i:i+T+1][None]).item() for i in range(0,min(len(y)-T,T*32),T)]
    model.train()
    return round(sum(scores)/len(scores),5)
psutil.cpu_percent()
if mode=='bench':
    batch=x[:T+1].repeat(B,1)
    for _ in range(3): step(batch)
    start=time.monotonic()
    for _ in range(20): step(batch)
    dt=(time.monotonic()-start)/20
    start=time.monotonic()
    evaluate()
    ev=time.monotonic()-start
    result=dict(id=fingerprint,tps=round(B*T/dt),seconds=round(total*dt+3*math.ceil(steps/100)*ev,2),steps=total)
    write('bench.json',result)
    print(result,flush=True)
    sys.exit()
if not P('bench.json').exists() or json.loads(P('bench.json').read_text())['id']!=fingerprint:
    sys.exit('Lancer python train.py bench pour ce corpus et cette machine')
stop=False
def halt(*args):
    global stop
    stop=True
signal.signal(signal.SIGTERM,halt)
signal.signal(signal.SIGINT,halt)
s=dict(i=0,tokens=0,best=None,bad=0,val=None,loss=None)
if P('last.pt').exists():
    ck=torch.load('last.pt',map_location='cpu',weights_only=True)
    assert ck['bpe']==digest(P('bpe.json').read_text()),'Tokenizer incompatible'
    model.load_state_dict(ck['model'])
    opt.load_state_dict(ck['opt'])
    if ck['key']==key:
        s=ck['state']
        torch.set_rng_state(ck['rng'])
    else:
        print('Nouveau corpus, reprise des poids et nouvelle validation')
    del ck
def checkpoint():
    save('last.pt',dict(model=model.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),state=s,key=key,bpe=digest(P('bpe.json').read_text())))
start=time.monotonic()
initial=s['i']
while s['i']<total and s['bad']<3:
    if stop or P('pause').exists(): break
    epoch,j=divmod(s['i'],steps)
    if j==0 or s['i']==initial:
        order=list(range(blocks))
        random.Random(42+epoch).shuffle(order)
    batch=torch.stack([x[k*T:k*T+T+1] for k in order[j*B:(j+1)*B]])
    s['loss']=step(batch)
    s['tokens']+=len(batch)*T
    s['i']+=1
    i=s['i']
    if (j+1)%100==0 or j+1==steps:
        s['val']=evaluate()
        if s['best'] is None or s['val']<s['best']-.001:
            s.update(best=s['val'],bad=0)
            save('best.pt',dict(model=model.state_dict(),key=key,step=i,bpe=digest(P('bpe.json').read_text())))
        else: s['bad']+=1
        checkpoint()
    elif i%50==0: checkpoint()
    if i%5==0 or i==1 or j+1==steps:
        report(**s,phase='En cours',pct=round(i*100/total,1),eta=round((time.monotonic()-start)*(total-i)/(i-initial)),total=total)
checkpoint()
phase='Terminé' if s['i']==total else 'Arrêt anticipé' if s['bad']>=3 else 'Pause'
report(**s,phase=phase,pct=round(s['i']*100/total,1),total=total)
if phase!='Pause': P('running').unlink(missing_ok=True)
