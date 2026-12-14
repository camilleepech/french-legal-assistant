# CLAUDE.md

LexFR : assistant d'information juridique sur le droit français (RAG sur la base LEGI de la DILA), projet du module EPF S9 « GenAI – Applied LLMs ». Thomas Hinton est seul à travailler sur ce repo, avec un agent.

## Reprendre le travail

1. Lis la **spec** : issue #1, **et ses commentaires**. Les commentaires consignent les décisions prises après la rédaction et priment sur le corps de l'issue.
2. Les tickets sont les sub-issues de #1, reliés par des dépendances « blocked by » natives. Prends le premier ticket de la **frontière** : ouvert, non assigné, sans blocker ouvert (requêtes dans `docs/agents/issue-tracker.md`).
3. Le ticket est terminé quand chacune de ses cases d'acceptation est cochée et vérifiée, sur la VM quand le critère porte sur la stack.

## Règles de travail

- **Une branche et une PR par ticket** (`feat/<n>-<slug>`, `chore/…`, `fix/…`). La PR contient `Closes #<n>` ; **Thomas merge**, l'agent ouvre la PR et s'arrête là.
- Issues, PR et docs du projet en **français** ; code, identifiants et messages de commit en anglais.
- **Les secrets restent dans le `.env` de la VM** : clés, jetons, mots de passe. Le repo est public ; dans git, on écrit des placeholders (`change-me`).
- Une décision qui modifie la spec devient un **commentaire sur #1** ; le corps de #1 reste figé.
- Chaque passage d'évaluation ajoute une ligne à `docs/experiments.md`.

## Environnement

- **VM de déploiement** : **`ssh lexfr-vm`** (alias configuré dans `~/.ssh/config` avec une clé dédiée, sans mot de passe), Ubuntu 24.04, 4 vCPU (Xeon 4210, AVX-512), 8 Go, 40 Go, `sudo` sans mot de passe. Accessible uniquement depuis le réseau de l'école. Hôte, utilisateur, dossier du repo sur la VM et mot de passe de secours : `.env.agent` à la racine (local, ignoré par git ; modèle dans `.env.agent.example`).
- **LLM 100 % local sur CPU** : `qwen2.5:3b` et `bge-m3` dans Ollama sur la VM. Le serveur de l'école (`locallm.mtp.epf.fr`) renvoie des 504 : il reste hors du chemin par défaut.
- Les tests tournent sans Ollama ni Qdrant (faux LLM et faux embedder) : voir le README.

## Agent skills

### Issue tracker

Issues et specs vivent dans les GitHub Issues de `camilleepech/french-legal-assistant` (CLI `gh`), avec sub-issues et dépendances « blocked by » natives. See `docs/agents/issue-tracker.md`.

### Triage labels

Les cinq labels canoniques, inchangés : `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context : `GLOSSARY.md` et `docs/adr/` à la racine, créés au besoin. See `docs/agents/domain.md`.
