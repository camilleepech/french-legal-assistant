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
docker compose exec lexfr-api lexfr check-embeddings   # bge-m3 local vs vecteurs publiés : > 0,95 attendu
docker compose exec lexfr-api lexfr set-state 20261201-000000   # date du dataset → active les mises à jour quotidiennes
make ask Q="Quelle est la durée maximale de la période d'essai d'un cadre ?"
```
Alternative (XML officiel, vectorisé sur CPU, plusieurs heures pour un gros code) : `make bootstrap`.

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

Mesures du 14/12/2026 : `qwen2.5:3b` (Q4_K_M) dans Ollama, Xeon Silver 4210, 4 vCPU, 8 Go, sans GPU.
Question type : « Combien de temps dure la période d'essai d'un cadre en CDI ? », 3 passages par ligne.

**Débit brut d'Ollama** (`/api/chat`, compteurs d'Ollama)

| | Valeur |
|---|---|
| Génération | **8,4 à 9,0 tokens/s** |
| Lecture du prompt (non mis en cache) | ~420 tokens/s |
| Réponse type | 100 à 150 tokens, 12 à 17 s |

**Bout en bout, via l'API LexFR en streaming** (ce que voit Open WebUI)

| Modèle | Premier token | Réponse complète |
|---|---|---|
| `lexfr-baseline` | ~1 s | 9 à 16 s |
| `lexfr-prompt` | 0,2 s à chaud ; ~9 s au premier appel après démarrage | 16 à 21 s |

La cible N2 (réponse complète < 60 s en p50, en streaming) est tenue sans RAG. Le temps des stratégies RAG
(recherche, reranker, prompt plus long) sera mesuré avec le Code du travail indexé.

**Mémoire**, stack au repos après une réponse : 4,1 Go utilisés sur 7,8 Go.

| Conteneur | RAM |
|---|---|
| Ollama (`qwen2.5:3b` chargé) | 2,6 Go |
| Open WebUI | 0,9 Go |
| n8n | 0,5 Go |
| API LexFR (reranker pas encore chargé) | 0,16 Go |
| Qdrant (index vide) | 0,04 Go |

## 5.7 Dépannage

| Symptôme | Solution |
|---|---|
| `permission denied … docker.sock` | `legal` pas encore dans le groupe `docker` : `sudo usermod -aG docker legal`, puis se reconnecter |
| Open WebUI : la question part, mais aucune réponse ne s'affiche | Le réseau de l'école bloque les websockets. `ENABLE_WEBSOCKET_SUPPORT=False` (déjà dans docker-compose) fait passer Open WebUI en polling HTTP ; sinon, passer par le tunnel SSH |
| Génération très lente | Type de CPU `host` ; baisser `LLM_MAX_TOKENS` ; vérifier `docker stats` |
| Modèles `lexfr` absents d'Open WebUI | `curl -H "Authorization: Bearer $LEXFR_API_KEY" localhost:8000/v1/models` ; vérifier l'URL et la clé de la connexion |
| Réponses qui ignorent les sources ou sont coupées | Contexte trop petit → `OLLAMA_CONTEXT_LENGTH=8192`, baisser `TOP_K` |
| Première requête RAG très lente | Téléchargement du reranker (~1 Go) au premier usage, mis en cache dans le volume `models` |
| `RuntimeError: No update state yet` | Lancer `lexfr set-state …` ou `lexfr bootstrap` une fois |
| OOM pendant un gros chargement | Charger les codes un par un (`load-hf --folders …`) ; Qdrant utilise la quantification int8 |
