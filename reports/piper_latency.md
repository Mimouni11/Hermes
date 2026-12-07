# Latence de synthèse Piper

Mesures CPU déjà consignées pour la voix **fr_FR-siwis-medium**. [Document de mesure](../docs/tts.md#measured)

| Réplique | Durée audio | Temps de synthèse |
|---|---:|---:|
| Confirmation de rendez-vous | 9,91 s | 0,99 s |
| Proposition de deux créneaux | 7,12 s | 0,31 s |
| Demande de répétition | 3,90 s | 0,14 s |
| Consigne de jeûne | 4,31 s | 0,13 s |

Sur un processus chaud, la synthèse est documentée à environ 0,1–1,0 s. En cas de succès du cache, le système réutilise le WAV. Les sources ne donnent ni le temps de chargement à froid propre à Piper, ni une mesure chronométrée de la lecture du cache, ni une série fondée sur les dix répliques les plus fréquentes. [Notes sur la latence](../docs/WP6.md#risks)
