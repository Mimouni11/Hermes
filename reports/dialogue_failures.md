# Rejeu des dialogues synthétiques

Le [journal complet](dialogue_live.txt) donne les écarts observés dans les 30 scénarios. Le [journal par tour](dialogue_live_turns.jsonl) enregistre les tentatives auprès du modèle et les compteurs disponibles. Le rejeu a utilisé Gemini et Qdrant en mémoire, avec un agenda temporaire initialisé pour chaque appel.

| Appel | Premier écart constaté | Observation |
|---|---:|---|
| D001 | 2 | Le choix du deuxième créneau passe par le contexte du modèle et déclenche une question. Il manque ensuite un tour pour confirmer. |
| D002 | 1 | Le modèle expire. L'examen EX104 reste indéterminé et l'agent demande une précision au lieu de proposer des créneaux. |
| D003 | 2 | Le choix est classé hors de la liste de créneaux et le modèle expire. L'agent demande une précision. |
| D004 | 3 | Le choix de créneau déclenche une question via le contexte du modèle. La confirmation est décalée au dernier tour. |
| D005 | 2 | Le portier classe le tour comme question médicale et transfère au lieu de préciser le côté. |
| D006 | 2 | Le modèle expire au choix du créneau et l'agent demande une précision. Au tour suivant, le changement d'examen attendu vers EX036 échoue et l'ancienne référence EX034 est conservée. |
| D007 | 1 | Le routage aboutit mais ne renseigne pas l'examen EX121 attendu. Le tour suivant est classé trop court. |
| D008 | 3 | La politique de frustration déclenche un transfert pendant la réservation, au tour prévu pour la confirmation. |
| D009 | 2 | Le quota bloque la requête au choix du créneau. La confirmation est décalée au dernier tour. |
| D010 | 2 | Le quota bloque la requête au choix du créneau. La confirmation est décalée au dernier tour. |
| D011 | 3 | Le quota bloque la requête au choix du créneau. La confirmation est décalée au dernier tour. |
| D012 | 2 | La question pratique reçoit une demande de précision pendant la réservation, avec refus de quota. |
| D013 | 2 | La question pratique reçoit une demande de précision pendant la réservation, avec refus de quota. |
| D014 | 2 | Le modèle expire pendant la question pratique. L'agent demande une précision avec EX006 en état plutôt que l'examen EX035 attendu. |
| D016 | 2 | Le quota bloque la requête au choix du créneau. L'agent demande une précision. Le transfert final a lieu. |
| D017 | 1 | Le portier hésite, le quota bloque la requête et l'examen EX121 attendu reste indéterminé. Le transfert final a lieu. |
| D019 | 2 | Le quota bloque la requête. L'agent demande une précision et ne récupère ni l'examen EX103 ni la proposition de créneaux attendue. |
| D020 | 2 | La politique de frustration déclenche un transfert au lieu d'une proposition de créneaux. |
| D024 | 2 | Le routage est ambigu et la politique de frustration transfère au lieu de terminer l'appel. |
| D027 | 1 | L'urgence médicale provoque le transfert avant que l'identifiant EX139 soit renseigné. Le transfert lui-même est conforme à l'attendu. |
| D030 | 4 | Le scénario échoue au contrôle final de réservation. Le journal par tour montre qu'au tour 3, après le rejet audio, le quota bloque la requête au choix du créneau. L'agent demande une précision au tour 3 et confirme seulement au tour 4. |
