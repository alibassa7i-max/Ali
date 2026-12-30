import tempfile,os,shutil,pathlib,secrets
from werkzeug.security import generate_password_hash
from model import *
torch.set_num_threads(2)
m=Nexus(565).eval()
a=torch.randint(565,(1,32))
b=a.clone()
b[:,16:]=0
assert torch.equal(m(a)[:,:16],m(b)[:,:16])
with tempfile.TemporaryDirectory() as tmp:
    for name in ('best.pt','bpe.json'): shutil.copy(name,tmp)
    os.chdir(tmp)
    P=pathlib.Path
    P('data').mkdir()
    P('secret').write_bytes(secrets.token_bytes(32))
    pw=secrets.token_hex()
    P('password').write_text(generate_password_hash(pw))
    import web
    c=web.app.test_client()
    def post(action,text=''):
        return c.post('/api/'+action,headers={'X-Nexus':'1'},json={'text':text})
    assert post('state').status_code==401
    assert post('login',pw).status_code==200
    assert post('memo','note privée').status_code==200
    assert post('chat','Bonjour').status_code==200
    s=post('state').get_json()
    assert s['memory']=='note privée' and len(s['rows'])==1
    print(s['rows'])
    assert post('add','Texte pour le test.').status_code==200
    assert post('logout').status_code==200 and c.get('/download/best.pt').status_code==403
print('OK')
