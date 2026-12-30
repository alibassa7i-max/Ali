# Nexus AI V1

Prototype privé pour Ubuntu 24.04 x86-64. Aucun poids, aucun tokenizer externe, aucune API payante. Le pilote valide le fonctionnement. Il ne produit pas encore un assistant fiable.

## Installation

Depuis PowerShell sur le PC où se trouve le ZIP, remplace utilisateur et IP par ceux du serveur.

    scp .\Nexus-AI-V1.zip utilisateur@IP:~/
    ssh -L 8787:127.0.0.1:8787 utilisateur@IP

Sur Ubuntu, dans cette session SSH, extrais dans un dossier neuf.

    python3 -m zipfile -e Nexus-AI-V1.zip nexus-install
    cd nexus-install/nexus
    sudo bash install.sh

L’installateur affiche les ressources, installe python3-venv, crée le compte système nexusv1 et /opt/nexus-v1, installe PyTorch CPU et les dépendances puis demande un mot de passe local. Il génère le corpus, entraîne le tokenizer, mesure le débit sur des poids jetables et active le service au démarrage. Si pip échoue après la création du compte, corrige la connexion puis relance sudo bash finish.sh depuis le dossier extrait. Les versions résolues sont dans /opt/nexus-v1/versions.txt.

Garde le tunnel ouvert. Depuis le même PC, ouvre http://127.0.0.1:8787 et connecte-toi. Sur téléphone, utilise une redirection locale SSH du port 8787 vers 127.0.0.1 port 8787 du VPS dans ton client SSH. Ne publie pas le port. Relance Benchmark depuis le panneau pour mesurer sous le quota du service. Attends la fin avant de démarrer. Un benchmark ne touche pas aux poids sauvegardés. Le premier vrai lancement initialise les poids avec la graine 42.

    sudo systemctl status nexus-v1 --no-pager
    sudo journalctl -u nexus-v1 -n 40 --no-pager
    sudo tail -f /opt/nexus-v1/job.log

Ctrl+C quitte la lecture du journal. Pour changer le mot de passe, depuis /opt/nexus-v1 avec un shell administrateur, lance runuser -u nexusv1 -- venv/bin/python setup.py puis redémarre le service. Les sessions déjà ouvertes restent valides avec le même secret.

## Modèle et expérience

7 blocs pré-normalisés, 5 têtes de 64, dimension 320, GELU, MLP 1280, attention causale, positions apprises sur 128 tokens, sortie liée à la table des tokens. Total = 4096 × 320 + 128 × 320 + 7 × (12 × 320² + 13 × 320) + 640 = 9 983 040. Le tokenizer BPE sur octets utilise 565 entrées sur la démo. Les autres lignes ne servent pas aux prédictions. 8 853 120 paramètres si on exclut les lignes réservées.

AdamW float32, LR 0,0003, dropout 0,1, norme du gradient limitée à 1, lots de 2 séquences, trois passages maximum. Les blocs complets sont mélangés à chaque passage. Le reliquat est ignoré. Validation sur les 32 premiers blocs complets au maximum tous les 100 pas et à chaque fin de passage. Arrêt après trois contrôles sans gain de 0,001. La loss affichée pour l’entraînement est celle du dernier lot. Le débit du benchmark exclut les trois étapes de chauffe et mesure vingt étapes. L’estimation ne couvre pas les écritures disque ni le démarrage.

## Données et sauvegardes

seed.py produit 316 exemples originaux dont 300 générés par six patrons. Les textes UTF-8 du dossier data sont séparés par des lignes vides, normalisés en NFC, dédupliqués à l’identique et répartis par empreinte stable (~10 % validation). Conserve uniquement du texte autorisé sans données personnelles. Limites de 8 à 32 000 caractères par document, 32 Mio au total et 1 Mio par requête JSON. Les variantes proches peuvent se retrouver dans les deux groupes. Pour mesurer le raisonnement, prévoir des familles d’exercices inédites. Commencer par diversifier fortement le français et les dialogues puis introduire les autres matières.

Ajoute des documents à l’arrêt et refais le benchmark. Le tokenizer reste figé. Un nouveau corpus reprend les poids et l’optimiseur de last.pt, remet à zéro le suivi des trois passages et remplace best.pt à la première validation. Sauvegarde avant modification. Pour une vraie campagne avec nouveau vocabulaire, arrête le service, archive le répertoire puis utilise un nouveau répertoire de travail vierge, sans bpe.json ni fichiers .pt. Ne mélange jamais des poids et un tokenizer différents.

Pause écrit last.pt. Sinon le programme sauvegarde tous les 50 pas et à chaque évaluation. Le marqueur running relance le travail après redémarrage du service. Une coupure brutale perd les pas depuis la dernière sauvegarde. Le bouton reprendre ne prolonge pas une campagne terminée. Exporte les deux .pt et bpe.json depuis le panneau, et conserve aussi data et les versions. La mémoire est une note externe affichée à part. SQLite conserve les dialogues et le panneau montre les 30 derniers échanges par discussion. Aucun apprentissage automatique sur les messages.

## Essais et suite

Après une campagne, lance venv/bin/python test.py sous le compte de service dans /opt/nexus-v1. Ce test vérifie la causalité, le refus sans authentification, la génération, l’historique, la note, l’ajout de texte et la déconnexion. Les mesures de référence proviennent uniquement du test local Debian avec PyTorch 2.16.0+cpu, quatre threads. Le service Ubuntu et la reprise après redémarrage physique restent à valider.

Le domaine ai.example.org reste inchangé. Vérifie d’abord les enregistrements Cloudflare et les sites Nginx existants, en particulier une éventuelle ancienne interface Ollama. Le fichier nginx.conf.example suppose un certificat déjà émis pour ce nom. Avant publication, ajouter Environment=HTTPS_ONLY=1 sous [Service], activer HTTPS et vérifier le certificat d’origine, la configuration Nginx et les règles d’accès privé. Ne pas appliquer cet exemple tel quel sans ces vérifications.

Les objectifs 25 M, 100 M et 1 Md restent désactivés. Les seuls poids, gradients et deux moments AdamW demandent environ 16 octets par paramètre en float32, soit 400 Mo, 1,6 Go et 16 Go respectivement, avant activations, processus et système. Mesurer à nouveau débit, pic mémoire et espace disque avant tout changement. V4 dépasse déjà les 8 Go.
