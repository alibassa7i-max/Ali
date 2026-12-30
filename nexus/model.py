import torch
from torch import nn
from torch.nn import functional as F
D,T,V,L,H=320,128,4096,7,5

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(D)
        self.qkv=nn.Linear(D,3*D)
        self.out=nn.Sequential(nn.Linear(D,D),nn.Dropout(.1))
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,4*D),nn.GELU(),nn.Linear(4*D,D),nn.Dropout(.1))

    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,t,3,H,d//H).permute(2,0,3,1,4)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=.1 if self.training else 0.)
        x=x+self.out(a.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)

class Nexus(nn.Module):
    def __init__(self,vocab):
        super().__init__()
        self.vocab=vocab
        self.emb=nn.Embedding(V,D)
        self.pos=nn.Embedding(T,D)
        self.blocks=nn.Sequential(*[Block() for _ in range(L)],nn.LayerNorm(D))
        for m in self.modules():
            if isinstance(m,(nn.Embedding,nn.Linear)):
                nn.init.normal_(m.weight,std=.02)
                if isinstance(m,nn.Linear):
                    nn.init.zeros_(m.bias)
        self.count=sum(p.numel() for p in self.parameters())
        assert self.count==9983040,self.count

    def forward(self,x):
        h=self.blocks(self.emb(x)+self.pos(torch.arange(x.size(1))))
        return F.linear(h,self.emb.weight[:self.vocab])
