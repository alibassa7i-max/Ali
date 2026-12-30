from pathlib import Path
docs="""Bonjour ! Comment vas-tu ?|Bonjour ! Je suis prêt à travailler avec toi.
Qui es-tu ?|Je suis Nexus AI, un petit modèle de langage expérimental.
Je ne comprends pas la question.|Quel mot veux-tu que je t’explique ?
Merci pour ton aide.|Avec plaisir !
Quelle est la capitale de la RDC ?|Kinshasa est la capitale de la République démocratique du Congo.
Pourquoi voit-on la Lune ?|Sa surface réfléchit la lumière du Soleil.
Quel est le rôle des racines ?|Elles fixent la plante au sol et absorbent de l’eau et des sels minéraux.
Comment reconnaître un verbe ?|On peut changer le temps de la phrase et observer quel mot change.
Quel est le pluriel de cheval ?|On écrit des chevaux.
Comment fonctionne une boucle ?|Elle répète une suite d’instructions.
Comment dire bonjour en Python ?|print("Bonjour")
Comment déclarer un score en Luau pour Roblox ?|local score = 0
Comment afficher un message en JavaScript ?|console.log("Bonjour");
Si tous les chats sont des mammifères et si Mimi est un chat, que sait-on ?|Mimi est un mammifère.
À quoi sert la validation ?|Elle mesure les erreurs sur des exemples séparés de ceux qui servent à apprendre.
Comment se forme la pluie ?|Dans un nuage, des gouttelettes grossissent et tombent quand elles deviennent assez lourdes.""".splitlines()
for i in range(1,51):
    for q,a in [('Combien font %d + %d ?'%(i,i+2),str(2*i+2)),('Quel est le double de %d ?'%i,str(2*i)),('Complète la suite %d, %d, %d.'%(i,i+3,i+6),'On ajoute 3 à chaque terme. La réponse est %d.'%(i+9)),('Calcule en Python le carré de %d.'%i,'print(%d ** 2)'%i),('Déclare une variable points égale à %d en Luau.'%i,'local points = %d'%i),('Déclare une constante prix de valeur %d en JavaScript.'%i,'const prix = %d;'%i)]:
        docs.append(q+'|'+a)
Path('data/demo.txt').write_text('\n\n'.join('Utilisateur : '+d.replace('|','\nNexus : ') for d in docs))
