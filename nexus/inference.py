from model import *
from corpus import digest,Tokenizer,Path
torch.set_num_threads(1)
@torch.inference_mode()
def generate(q,history):
    tok=Tokenizer.from_file('bpe.json')
    ck=torch.load('best.pt',weights_only=True,map_location='cpu')
    assert ck['bpe']==digest(Path('bpe.json').read_text())
    m=Nexus(tok.get_vocab_size()).eval()
    m.load_state_dict(ck['model'])
    prefix=''.join(f'Utilisateur : {u}\nNexus : {a}<eos>' for u,a in history)
    ids=tok.encode(prefix+'Utilisateur : '+q+'\nNexus :').ids
    out=[]
    for _ in range(48):
        logits=m(torch.tensor([ids[-T:]]))[0,-1]
        val,ix=logits.topk(15)
        i=ix[torch.multinomial((val/.75).softmax(0),1)].item()
        if i==0: break
        ids.append(i)
        out.append(i)
    return tok.decode(out).strip() or '∅'
