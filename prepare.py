import hashlib,random,re,json,unicodedata,array
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer,models,pre_tokenizers,trainers,decoders
rng=random.Random(42)
def clean(t):
    return ' '.join(unicodedata.normalize('NFC',t).split())
def key(t):
    return hashlib.sha256(re.sub(r'\W+','',t.casefold()).encode()).hexdigest()
def ok(t):
    return not re.search(r'https?://|@|<eos>|\ufffd|\.\.\.|ChatGPT|OpenAI|GPT-\d|mot de passe|(?:\d[ .-]?){8}',t,re.I)
train=[];valid=[];seen=set()
def add(q,a,split=None,weight=1):
    k=key(q)
    if k in seen:return
    seen.add(k)
    val=int(k[:8],16)%20==0 if split is None else split
    (valid if val else train).append((q,a,1 if val else weight))
for line in Path('saluts.txt').read_text().strip().splitlines():
    q,a=line.split('|')
    for i,s in enumerate(q.split('/')):
        add(s,a,i==0,16)
for i in range(1,101):
    j=(i*7)%47+1
    for q,a in [(f'Combien font {i} + {j} ?',f'{i} + {j} = {i+j}.'),(f'Quel est le double de {i} ?',f'Le double de {i} est {2*i}.'),(f'Affiche {i} en Python.',f'print({i})'),(f'Déclare un score de {i} en Luau pour Roblox.',f'local score = {i}'),(f'Déclare une constante prix de valeur {i} en JavaScript.',f'const prix = {i};')]:
        add(q,a,i%10==0)
for r in json.loads(Path('fr.json').read_bytes()):
    q=clean(r['instruction']+' '+(r['input'] or ''))
    a=clean(r['output'] or '')
    if 8<=len(q)<=210 and 12<=len(a)<=380 and ok(q+a) and not re.search(r'\d|calcul|série|suite logique|équation|combien|traduis|traduire',q+' '+a,re.I):
        add(q,a)
rng.shuffle(train);rng.shuffle(valid)
wiki=[[],[]];size=0
with open('attribution.jsonl','w') as attr:
    for batch in pq.ParquetFile('wiki.parquet').iter_batches(64,columns=['title','url','text'],use_threads=False):
        for r in batch.to_pylist():
            t=clean(r['text'][:2100])
            t=t[:t.rfind('. ')+1]
            if len(t)<350 or not ok(t) or t.count(' ')<len(t)//10:continue
            k=key(t[:300])
            if k in seen:continue
            seen.add(k)
            v=int(k[:8],16)%20==0
            wiki[int(v)].append(t);size+=len(t)
            attr.write(json.dumps([r['title'],r['url'],k,v],ensure_ascii=False)+'\n')
        if size>=24000000:break
if len(train)<2000 or size<2000000:raise ValueError('Données insuffisantes')
for w in wiki:rng.shuffle(w)
tok=Tokenizer(models.BPE())
tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder=decoders.ByteLevel()
texts=wiki[0][:2800]+[q+' '+a for q,a,_ in train[:16000]]
tok.train_from_iterator(texts,trainer=trainers.BpeTrainer(vocab_size=4096,min_frequency=3,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=['<eos>'],show_progress=False))
assert tok.get_vocab_size()==4096
tok.save('bpe.json')
def enc(s):return tok.encode(s).ids
stats={}
for v,rows in enumerate([train,valid]):
    pre=array.array('H');chat=[];mask=[]
    for t in wiki[v]:pre.extend(enc(t)+[0])
    for q,a,w in rows:
        p=enc('Utilisateur : '+q+'\nNexus :')
        z=enc(' '+a)+[0]
        seq=p+z
        pre.extend(seq)
        if len(seq)>129:continue
        chat.extend([seq+[0]*(129-len(seq))]*w)
        mask.extend([[len(p)-1,len(seq)-1]]*w)
    n=(len(pre)-1)//128
    arr=np.frombuffer(pre,dtype=np.uint16)
    np.save(f'base{v}',arr[:n*128+1])
    np.save(f'chat{v}',np.array(chat,dtype=np.uint16))
    np.save(f'mask{v}',np.array(mask,dtype=np.int16))
    stats['validation' if v else 'train']=dict(articles=len(wiki[v]),questions=len(rows),base_tokens=n*128,chat_rows=len(chat),answer_tokens=sum(b-a for a,b in mask))
    assert len(chat)>100
print(stats)
Path('stats.json').write_text(json.dumps(stats))
