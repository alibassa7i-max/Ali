from pathlib import Path
import hashlib,json,re,unicodedata,random
from tokenizers import Tokenizer,models,pre_tokenizers,trainers,decoders
from model import V
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def prepare():
    files=sorted(Path('data').glob('*.txt'))
    if sum(p.stat().st_size for p in files)>32*1024**2:
        raise ValueError('Limite V1 : 32 Mio de texte')
    docs={}
    for p in files:
        for s in re.split(r'\n[ \t]*\n+',p.read_text(encoding='utf-8-sig')):
            s=unicodedata.normalize('NFC',re.sub(r'[\x00-\x08\x0b-\x1f]','',s)).strip()
            if 8<=len(s)<=32000:
                docs[digest(s)]=s
    tr,va=[],[]
    for h,s in sorted(docs.items()):
        (va if int(h[:8],16)%10==0 else tr).append(s)
    path=Path('bpe.json')
    if not tr or not va: raise ValueError('Corpus insuffisant')
    if not path.exists():
        tok=Tokenizer(models.BPE())
        tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder=decoders.ByteLevel()
        tok.train_from_iterator(tr,trainer=trainers.BpeTrainer(vocab_size=V,min_frequency=2,initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),special_tokens=['<eos>'],show_progress=False))
        tok.save('tmp.json')
        Path('tmp.json').replace(path)
    tok=Tokenizer.from_file(str(path))
    def pack(rows):
        random.Random(13).shuffle(rows)
        return [i for s in rows for i in tok.encode(s).ids+[0]]
    return tok,pack(tr),pack(va),digest(''.join(sorted(docs))+path.read_text())
