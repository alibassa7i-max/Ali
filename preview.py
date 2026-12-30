from model import *
from tokenizers import Tokenizer
from pathlib import Path
import json,sys
torch.set_num_threads(2)
tok=Tokenizer.from_file('bpe.json')
path='test-chat.pt' if '--test' in sys.argv else 'chat.pt'
ck=torch.load(path,map_location='cpu',weights_only=True)
assert ck['uid']==json.loads(Path('bench.json').read_text())['uid']
m=Nexus(V).eval()
m.load_state_dict(ck['model'])
@torch.inference_mode()
def answer(q):
    ids=tok.encode('Utilisateur : '+q+'\nNexus :').ids[-96:]
    out=[]
    for _ in range(min(72,129-len(ids))):
        logits=m(torch.tensor([ids+out]))[0,-1]
        if out:logits[list(set(out[-12:]))]-=.6
        i=int(logits.argmax())
        if not i:break
        out.append(i)
    return tok.decode(out).strip()
for q in ['Wesh toi ça va','Tu t’appelles comment toi','Quel est le double de 40 ?','À quoi sert la lumière ?','Comment dire bonjour en Python ?']:
    print(q,'→',repr(answer(q)))
