#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
grep PRETTY_NAME /etc/os-release
nproc
free -h
df -h /
for f in /sys/fs/cgroup/{cpu.max,memory.max}; do if [[ -r "$f" ]]; then cat "$f"; fi; done
if [[ $EUID -ne 0 ]]; then echo 'Utilise sudo bash install.sh'; exit 1; fi
if [[ -e /opt/nexus-v1 || -e /etc/systemd/system/nexus-v1.service ]] || id nexusv1 &>/dev/null; then echo "Installation existante. Voir README.md"; exit 1; fi
if ss -lntH | grep -E ':8787 ' >/dev/null; then echo 'Port 8787 occupé'; exit 1; fi
apt-get update
apt-get install -y python3-venv
useradd -r -m -d /opt/nexus-v1 -s /usr/sbin/nologin nexusv1
chmod 700 /opt/nexus-v1
install -m 0640 -g "$(id -gn nexusv1)" *.py *.html requirements.txt /opt/nexus-v1/
install -m 644 nexus-v1.service /etc/systemd/system/
bash finish.sh
