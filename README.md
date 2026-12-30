# Nexus V1.1 — pilote français

Sur le Linode où V1 est installée, lancer en root bash nexus11.sh. Ce script installe dans /opt/nexus11 et prépare le corpus avec le compte nexusv1. Il faut environ 500 Mo de téléchargements, au moins 4 Gio de disque et 4 Gio de RAM disponibles au départ. Aucune API payante, aucun poids ni tokenizer fourni. La V1 continue à servir le site. Ne pas démarrer deux entraînements en parallèle. Les deux unités systemd partagent les mêmes réglages de ressources mais leurs limites sont individuelles.

* Suivi de la préparation : journalctl -u nexus11-prepare -f
* Résumé : cat /opt/nexus11/{stats,bench}.json
* Relancer une préparation interrompue : systemctl start nexus11-prepare
* Après le benchmark : systemctl enable --now nexus11
* Suivi : journalctl -fu nexus11 ou cat /opt/nexus11/progress.json
* Pause persistante : systemctl disable --now nexus11
* Reprise : systemctl enable --now nexus11
* Test après entraînement : cd /opt/nexus11 && runuser -u nexusv1 -- /opt/nexus-v1/venv/bin/python preview.py

Ne pas copier les poids sur V1. Le vocabulaire et le format des sauvegardes sont différents. L'interface V1 ne contrôle pas cette campagne. Prévoir une bascule ultérieure après comparaison des sorties. Le benchmark est jetable, le démarrage réel réinitialise le modèle avec la graine 177. Les sauvegardes last.pt, base.pt et chat.pt sont locales. La reprise exige les mêmes données, le même code de calcul et la même version de torch. Conserver ce dossier en entier. Si le VPS redémarre avec l'unité activée, la dernière sauvegarde est reprise. Une coupure brutale peut perdre 200 étapes. Le calcul est limité à 375 % de CPU et 5 Gio. Les mesures du benchmark sont des estimations hors validation, chargement et sauvegardes. Les positions incluent le remplissage, les cibles seules contribuent à la loss. La validation suit un échantillon fixe de 192 blocs par phase. Les deux loss ne sont pas comparables. Un arrêt anticipé peut survenir après quatre contrôles sans amélioration de 0,001.

## Données

Les URL figées sont dans sources et les empreintes SHA-256 dans sums. Textes téléchargés sur le serveur et non inclus dans le dépôt.

* Contributeurs de Wikipédia en français, extraction Wikimedia du 1er novembre 2023, fragment 0001. CC BY-SA 3.0 selon la fiche https://huggingface.co/datasets/wikimedia/wikipedia . Licence https://creativecommons.org/licenses/by-sa/3.0/ . Extraits abrégés, nettoyés et tokenisés. Les titres, URL vers les articles avec leurs historiques de contributions, empreintes et séparation validation sont conservés dans attribution.jsonl. Les extraits adaptés restent sous CC BY-SA 3.0.
* jpacifico, French-Alpaca-dataset-Instruct-55K, https://huggingface.co/datasets/jpacifico/French-Alpaca-dataset-Instruct-55K , Apache 2.0 selon sa fiche https://www.apache.org/licenses/LICENSE-2.0 . Instructions synthétiques filtrées, normalisées et reformattées. Des erreurs et biais restent possibles.
* Salutations originales avec une formulation réservée par groupe et pondération des autres, plus exercices originaux générés en Python. Les exemples servent uniquement pendant l'apprentissage. Les réponses du test sont générées. Déduplication par question normalisée et par début d'article, sans garantie contre les paraphrases. La validation ne mesure pas la fiabilité factuelle. Ne pas redistribuer le corpus sans respecter les licences et l'attribution.

Un seul passage sur les articles et dialogues, puis jusqu'à trois passages sur des exemples qui tiennent dans la fenêtre. Le masque exclut questions et remplissage de la loss en dialogue. Le tokenizer BPE sur octets est appris uniquement sur un sous-ensemble du train. La limite de 128 tokens reste celle de V1. Le modèle n'apprend pas automatiquement depuis l'historique privé.
