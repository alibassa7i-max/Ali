#!/bin/bash
set -euo pipefail
cd /opt/nexus-v1
runuser -u nexusv1 -- bash -ec '
umask 077
mkdir -p data
python3 -m venv venv
venv/bin/python -m pip install "torch>=2.10,<3" --index-url https://download.pytorch.org/whl/cpu
venv/bin/python -m pip install -r requirements.txt
test -e data/demo.txt || venv/bin/python seed.py
test -e password || venv/bin/python setup.py
venv/bin/python -m pip check
venv/bin/python -m pip freeze > versions.txt
venv/bin/python train.py bench
'
systemctl daemon-reload
systemctl enable --now nexus-v1
systemctl --no-pager status nexus-v1
