from model import *
import os,sys,math,time,random,psutil,signal,fcntl,hashlib,json
from pathlib import Path as P
import numpy as np
mode=sys.argv[1]
assert mode in ['bench','train','test']
lock=P('lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
torch.set_num_interop_threads(1)
torch.set_num_threads(4)
finger=hashlib.sha256()
for f in sorted(P('.').glob('*.npy'))+[P(i) for i in ['bpe.json','model.py','coach.py']]:
    finger.update(f.read_bytes())
uid=finger.hexdigest()+torch.__version__
def put(name,x):
    p=P(name+'.tmp')
    if name.endswith('.pt'):torch.save(x,p)
    else:p.write_text(json.dumps(x,ensure_ascii=False))
    p.replace(name)
def load(name):
    c=torch.load(name,map_location='cpu',weights_only=True)
    assert c['uid']==uid
    return c
def dataset(phase,v):
    def read(k):return torch.from_numpy(np.load(k+str(v)+'.npy').astype('int32'))
    if phase=='base':return read(phase).unfold(0,129,128),None
    return read(phase),read('mask')
def objective(m,d,idx):
    x=d[0][idx].long()
    y=x[:,1:].clone()
    if d[1] is not None:
        a,b=d[1][idx].T
        pos=torch.arange(128)[None,:]
        y[(pos<a[:,None])|(pos>=b[:,None])]=-100
    return F.cross_entropy(m(x[:,:128]).flatten(0,1),y.flatten()),int((y!=-100).sum())
def new():
    m=Nexus(V)
    return m,torch.optim.AdamW(m.parameters(),lr=.00035,weight_decay=.05,foreach=False)
def step(m,opt,d,idx):
    opt.zero_grad(set_to_none=True)
    loss,n=objective(m,d,idx)
    loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return loss.item(),n
def rss():return round(psutil.Process().memory_info().rss/1048576)
if mode=='bench':
    d=dataset('base',0)
    m,opt=new()
    results=[]
    for nt,B in [(3,4),(4,2),(4,4),(4,8),(4,16)]:
        torch.set_num_threads(nt)
        for j in range(2):step(m,opt,d,list(range(B)))
        start=time.monotonic()
        for j in range(6):step(m,opt,d,list(range(j*B,j*B+B)))
        tps=round(6*B*T/(time.monotonic()-start))
        print(nt,'threads, lot',B,':',tps,'positions/s,',rss(),'Mio')
        if rss()<3500 and psutil.virtual_memory().available>1400*1048576:
            results.append((tps,nt,B))
    rate,nt,B=max(results)
    total=sum(len(dataset(p,0)[0])*T*e for p,e in [('base',1),('chat',3)])
    result=dict(threads=nt,batch=B,positions_s=rate,positions_max=total,heures_calcul_estimees=round(total/rate/3600,2))
    print('Choix',result)
    put('bench.json',dict(result,uid=uid))
    sys.exit()
cfg=json.loads(P('bench.json').read_text())
assert cfg['uid']==uid
torch.set_num_threads(cfg['threads'])
B=cfg['batch']
stop=False
def halt(*args):
    global stop
    stop=True
for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,halt)
@torch.no_grad()
def evaluate(m,d):
    m.eval();s=n=0
    for i in range(0,min(192,len(d[0])),B):
        l,k=objective(m,d,list(range(i,min(i+B,len(d[0])))))
        s+=l.item()*k;n+=k
    m.train()
    return s/n
smoke=mode=='test'
prefix='test-' if smoke else ''
last=prefix+'last.pt'
torch.manual_seed(177)
st=dict(phase='base',i=0,positions=0,targets=0,best=None,bad=0,val=None)
m,opt=new()
if P(last).exists():
    ck=load(last)
    st=ck['state']
    m.load_state_dict(ck['model'])
    opt.load_state_dict(ck['opt'])
    torch.set_rng_state(ck['rng'])
    del ck
def save():
    put(last,dict(model=m.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),state=st,uid=uid))
def log(label):
    data=dict(st,etat=label,cpu=psutil.cpu_percent(),ram_Mio=rss())
    put(prefix+'progress.json',data)
    print(label,st['phase'],f"{st['i']}/{st['total']}",'positions',st['positions'],'cibles',st['targets'],'loss',round(st.get('loss',0),4),'val',st['val'],'Mio',rss(),'CPU %',data['cpu'],'reste phase (s)',st.get('eta'))
while st['phase']!='fini':
    p=st['phase']
    tr,va=dataset(p,0),dataset(p,1)
    count=2*B if smoke else len(tr[0])
    steps=math.ceil(count/B)
    total=st['total']=steps*(1 if p=='base' or smoke else 3)
    interval=max(1,min(500,steps//3))
    first=st['i'];start=time.monotonic()
    while st['i']<total and st['bad']<4:
        if stop:
            save();log('Pause');sys.exit()
        epoch,j=divmod(st['i'],steps)
        if not j or st['i']==first:
            order=list(range(count));random.Random(100+epoch).shuffle(order)
        idx=order[j*B:(j+1)*B]
        lr=.00045 if p=='base' else .00016
        rate=min(1,(st['i']+1)/max(1,min(180,total*.05)))
        opt.param_groups[0]['lr']=lr*rate*(.55+.45*math.cos(math.pi*st['i']/total))
        l,n=step(m,opt,tr,idx)
        i=st['i']+1
        st.update(i=i,loss=l,positions=st['positions']+len(idx)*128,targets=st['targets']+n)
        check=i%interval==0 or i==total
        if check:
            st['val']=evaluate(m,va if not smoke else (va[0][:B],None if va[1] is None else va[1][:B]))
            if st['best'] is None or st['val']<st['best']-.001:
                st.update(best=st['val'],bad=0)
                put(prefix+p+'.pt',dict(model=m.state_dict(),uid=uid,step=i,val=st['val']))
            else:st['bad']+=1
        if check or i%200==0:save()
        if check or i==first+1 or i%40==0:
            st['eta']=round((time.monotonic()-start)*(total-i)/(i-first));log('En cours')
    log('Fin de phase')
    if p=='base':
        m,opt=new()
        m.load_state_dict(load(prefix+'base.pt')['model'])
        st.update(phase='chat',i=0,best=None,bad=0,val=None)
    else:st['phase']='fini'
    save()
log('Terminé')
