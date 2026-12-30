from pathlib import Path
from werkzeug.security import generate_password_hash
import getpass,secrets,os
os.umask(0o077)
if not Path('secret').exists(): Path('secret').write_bytes(secrets.token_bytes(32))
pwd=getpass.getpass('Choisis un mot de passe Nexus (14 caractères minimum) : ')
if len(pwd)<14 or pwd!=getpass.getpass('Confirme le mot de passe : '): raise SystemExit('Mot de passe trop court ou différent')
Path('password').write_text(generate_password_hash(pwd))
