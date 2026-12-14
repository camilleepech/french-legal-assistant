# 5. Déploiement sur la VM Proxmox

## 5.1 La VM de l'école

| Ressource | Valeur réelle |
|---|---|
| Hôte | `10.3.54.186` (Proxmox, accessible uniquement depuis le réseau de l'école) |
| OS | Ubuntu 24.04, Docker + Docker Compose v2 |
| vCPU | 4, **type `host`** (Xeon Silver 4210, AVX-512) |
| RAM | 8 Go, sans swap |
| Disque | 40 Go |
| GPU | aucun : tout tourne sur CPU |
| Utilisateur | `legal`, membre du groupe `docker` (`sudo usermod -aG docker legal`, puis se reconnecter) |

**Le type de CPU doit être `host`.** Dans Proxmox : VM → Hardware → Processors → Type : `host`, puis redémarrer la VM.
Les types par défaut (`kvm64`, `x86-64-v2-AES`) masquent AVX2/AVX-512 et rendent Ollama plusieurs fois plus lent.
Vérification dans la VM : `grep -o -m1 avx512f /proc/cpuinfo`.

**LLM 100 % local** : `qwen2.5:3b` (génération) et `bge-m3` (embeddings) tournent dans le conteneur Ollama de la VM.
Le serveur LLM de l'école (`locallm.mtp.epf.fr`) renvoie des 504 : il n'est pas utilisé. Pour le rebrancher plus tard,
décommenter `LLM_BASE_URL` / `LLM_API_KEY` dans `.env`.

## 5.2 Installation

```bash
git clone https://github.com/camilleepech/french-legal-assistant.git && cd french-legal-assistant
cp .env.example .env && chmod 600 .env
# remplacer chaque change-me par un secret aléatoire, et indiquer l'IP de la VM
for k in LEXFR_API_KEY LEXFR_ADMIN_TOKEN WEBUI_SECRET_KEY; do
  sed -i "s|^$k=change-me|$k=$(openssl rand -hex 24)|" .env
done
sed -i "s|^VM_HOST=localhost|VM_HOST=10.3.54.186|" .env
make up                                  # construit lexfr-api et démarre ollama, qdrant, open-webui, n8n
docker compose logs -f ollama-pull       # attendre qwen2.5:3b + bge-m3 (~3 Go)
docker compose ps                        # tous les services running / healthy
```

Le `.env` reste **sur la VM uniquement** (ignoré par git). Le repo est public : on n'y écrit que des placeholders.

Ports exposés :

| Service | Port | Accès |
|---|---|---|
| Open WebUI | 3000 | réseau de l'école |
| API LexFR | 8000 | réseau de l'école, jeton `LEXFR_API_KEY` exigé |
| n8n | 5678 | réseau de l'école |
| Ollama | 11434 | `127.0.0.1` seulement |
| Qdrant | 6333 | `127.0.0.1` seulement : `ssh -L 6333:localhost:6333 legal@10.3.54.186` puis http://localhost:6333/dashboard |

Hors du réseau de l'école : `ssh -L 3000:localhost:3000 legal@10.3.54.186`, puis http://localhost:3000.

Tous les services ont `restart: unless-stopped` et le service Docker est activé au démarrage : la stack revient seule
après un redémarrage de la VM. `ollama-pull` est une tâche ponctuelle, qui ne repart pas (les modèles restent dans le volume).

## 5.3 Charger le droit

```bash
make ingest-sample     # test rapide sur les fixtures (10 s)
make load-hf           # RAPIDE : codes de LEXFR_CODES pré-vectorisés (dataset DINUM / AgentPublic)
docker compose exec lexfr-api lexfr stats              # nombre de chunks indexés
docker compose exec lexfr-api lexfr check-embeddings   # bge-m3 local vs vecteurs publiés : > 0,95 attendu
docker compose exec lexfr-api lexfr set-state 20261031-080840   # date du dataset → point de départ des mises à jour DILA
make ask Q="Quelle est la durée maximale de la période d'essai d'un cadre ?"
```
Alternative (XML officiel, vectorisé sur CPU, plusieurs heures pour un gros code) : `make bootstrap`.

**Code du travail, chargé le 14/12/2026** (`LEXFR_CODES=LEGITEXT000006072050`) :

| | Valeur |
|---|---|
| Fichier téléchargé | `data/legi-latest/legi_code_du_travail/…part_0.parquet`, 262 Mo |
| Durée de `load-hf` | ~1 min 20 (aucun calcul d'embedding) |
| Articles en vigueur (`VIGUEUR`, plus `VIGUEUR_DIFF` : versions futures) | 11 572 |
| Chunks indexés (`lexfr stats`) | 11 871 |
| `check-embeddings` (50 chunks) | cosinus min 0,9999, moyen 1,0000 |
| Date du dataset | dossier mis à jour sur Hugging Face le 31/10/2026 08:08 UTC → `set-state 20261031-080840` |

La date du dataset se lit avec `HfApi().get_paths_info(…, expand=True).last_commit`. Les archives quotidiennes
de la DILA ne remontent qu'au 08/11/2026 (date du dernier dump global) : les modifications publiées entre le 31/10 et le 08/11
ne sont rattrapables qu'avec `make bootstrap`.

## 5.4 Open WebUI (http://10.3.54.186:3000)

1. Créer le compte administrateur : le premier utilisateur inscrit devient admin.
2. Les modèles `lexfr`, `lexfr-rag-*`, `lexfr-prompt` et `lexfr-baseline` viennent de la connexion LexFR ; `qwen2.5:3b` vient d'Ollama.
   S'ils manquent : Admin Panel → Settings → Connections → OpenAI → `http://lexfr-api:8000/v1`, clé = `LEXFR_API_KEY` du `.env`.
3. Chaque réponse d'un modèle `lexfr*` se termine par l'avertissement juridique, ajouté par le code (pas par le LLM).
4. **Tool** : Workspace → Tools → + → coller `openwebui/tools/french_law_search.py`.
5. **Filter** : Admin Panel → Functions → + → `openwebui/functions/legal_disclaimer_filter.py`.
6. **Comparaison avec le RAG intégré** : `make export-kb`, puis copier `data/processed/markdown/*.md` dans Workspace → Knowledge.
   Les variables d'environnement de docker-compose ne s'appliquent qu'au premier démarrage ; ensuite, c'est l'interface Admin qui fait foi.

## 5.5 n8n (http://10.3.54.186:5678)

```bash
make n8n-import       # importe n8n/workflows/*.json
```
Activer le workflow *LexFR – nightly LEGI update* : il tourne à 05:30, appelle `/admin/update`, puis vérifie `/admin/status`.

## 5.6 Performances mesurées sur la VM

Mesures du 14/12/2026 : `qwen2.5:3b` (Q4_K_M) dans Ollama, Xeon Silver 4210, 4 vCPU, 8 Go, sans GPU ;
Code du travail indexé, reranker int8 actif, `CANDIDATES_K=20`, `TOP_K=6`, `RERANK_MAX_CHARS=800`.

**Débit brut d'Ollama** (compteurs d'Ollama)

| | Valeur |
|---|---|
| Lecture du prompt | **35 à 40 tokens/s**, quelle que soit la longueur (limite de calcul des 4 vCPU) |
| Génération | 8,4 à 9,0 tokens/s, 6,2 à 6,6 tokens/s quand la RAM est pleine |

Le chiffre de ~420 tokens/s noté au ticket #2 était faux (probablement un prompt déjà en cache dans Ollama).

**Recherche** (`POST /search`, à chaud, 8 requêtes)

| | Médiane | Max |
|---|---|---|
| Hybride sans reranker | 0,17 s | 0,38 s |
| Hybride + reranker int8 (20 candidats) | **2,73 s** | 2,96 s |
| Même chose avec le reranker fp32 | 5,9 s | 6,2 s |
| fp32, 30 candidats non tronqués | 11,9 s | 17,7 s |

Premier appel après démarrage de l'API : +5 s (chargement du reranker, mis en cache dans le volume `models`).

Effet de la troncature à 800 caractères (reranker int8, 20 candidats, 8 questions) : même premier article sur 8/8,
4,75 articles communs sur 6 en moyenne avec le classement sur texte complet, 2,7 s au lieu de 4,9 s. L'effet sur
le Recall@5 reste à mesurer avec le jeu d'évaluation.

**Bout en bout, `lexfr` en streaming** (4 questions du Code du travail)

| | Médiane | Max |
|---|---|---|
| Premier token | 59 s | 66 s |
| Réponse complète | 88 s | 193 s (réponse coupée à `LLM_MAX_TOKENS=800`) |

Le temps se passe à lire le prompt : 6 sources font 2 100 à 2 500 tokens, soit ~60 s. La recherche et le reranking
ne pèsent que 3 s. **La cible N2 (p50 < 60 s) n'est pas tenue avec le RAG** : la réduction des sources envoyées au LLM
(`TOP_K`, longueur des articles) est à régler et mesurer dans l'évaluation. Sans RAG (`lexfr-prompt`), la réponse
complète prend 16 à 21 s.

**Mémoire**, stack complète après des réponses RAG : 6,9 à 7,3 Go utilisés sur 7,8 Go, sans swap.

| Conteneur | RAM |
|---|---|
| Ollama (`qwen2.5:3b` + `bge-m3` chargés) | 4,0 à 4,7 Go |
| API LexFR (reranker int8 chargé) | 0,9 Go (1,7 Go avec le reranker fp32) |
| Open WebUI | 0,65 Go |
| n8n | 0,43 Go |
| Qdrant (Code du travail) | 0,08 Go |

Avec le reranker fp32, la VM est montée à 7,46 Go. Pendant les tests, le noyau a tué Ollama trois fois par manque
de mémoire, chaque fois qu'un script de mesure chargeait un second reranker à côté de l'API : d'où le reranker int8
par défaut. Ne pas lancer de second process de reranking à côté de la stack ; Ollama se recharge seul après un OOM.

## 5.7 Dépannage

| Symptôme | Solution |
|---|---|
| `permission denied … docker.sock` | `legal` pas encore dans le groupe `docker` : `sudo usermod -aG docker legal`, puis se reconnecter |
| Open WebUI : la question part, mais aucune réponse ne s'affiche | Le réseau de l'école bloque les websockets. `ENABLE_WEBSOCKET_SUPPORT=False` (déjà dans docker-compose) fait passer Open WebUI en polling HTTP ; sinon, passer par le tunnel SSH |
| Génération très lente | Type de CPU `host` ; baisser `LLM_MAX_TOKENS` ; vérifier `docker stats` |
| Modèles `lexfr` absents d'Open WebUI | `curl -H "Authorization: Bearer $LEXFR_API_KEY" localhost:8000/v1/models` ; vérifier l'URL et la clé de la connexion |
| Réponses qui ignorent les sources ou sont coupées | Contexte trop petit → `OLLAMA_CONTEXT_LENGTH=8192`, baisser `TOP_K` |
| Première requête RAG très lente | Téléchargement du reranker (~280 Mo en int8) au premier usage, mis en cache dans le volume `models` |
| Reranking lent (> 3 s) | Vérifier `RERANKER_MODEL=…-int8`, `CANDIDATES_K=20` et `RERANK_MAX_CHARS=800` dans le `.env` |
| `Out of memory: Killed process … (llama-server)` dans `dmesg` | RAM pleine : reranker fp32, ou process lancés à côté de la stack ; `docker stats`, puis revenir au reranker int8 |
| `RuntimeError: No update state yet` | Lancer `lexfr set-state …` ou `lexfr bootstrap` une fois |
| OOM pendant un gros chargement | Charger les codes un par un (`load-hf --folders …`) ; Qdrant utilise la quantification int8 |
