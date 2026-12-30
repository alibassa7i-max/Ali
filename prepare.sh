#!/bin/bash
set -euo pipefail
cd /opt/nexus11
export RAYON_NUM_THREADS=2
export OMP_NUM_THREADS=2
py=/opt/nexus-v1/venv/bin/python
if [[ ! -e stats.json ]]; then
  "$py" -m pip install --disable-pip-version-check --target ./libs --no-deps --only-binary=:all: pyarrow==25.0.1
  mapfile -t urls < sources
  for n in 0 1; do
    if [[ $n == 0 ]]; then file=fr.json; else file=wiki.parquet; fi
    if ! grep " $file$" sums | sha256sum -c --status -; then
      curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 --connect-timeout 30 --max-time 900 "${urls[n]}" -o "$file.tmp"
      mv "$file.tmp" "$file"
    fi
  done
  sha256sum -c sums
  PYTHONPATH=./libs "$py" -u prepare.py
fi
"$py" -u coach.py bench
echo 'Prêt. Pour lancer : systemctl enable --now nexus11'
