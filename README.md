# Mo3allimAI

### L'intelligence artificielle au service de l'enseignement et de la création pédagogique

## Sommaire

- [01. Vision du projet](#-01--vision-du-projet)
- [02. Problématique et objectifs](#-02--problématique-et-objectifs)
- [03. Fonctionnalités](#-03--fonctionnalités-principales)
- [04. Architecture globale](#-04--architecture-globale)
- [05. Environnement technologique](#-05--environnement-technologique)
- [06. Organisation du projet](#-06--organisation-du-projet)
- [07. Architecture du système RAG](#-07--architecture-du-système-rag)
- [08. Traitement intelligent des documents](#-08--traitement-intelligent-des-documents)
- [09. Recherche hybride et récupération contextuelle](#-09--recherche-hybride-et-récupération-contextuelle)
- [10. Génération pédagogique](#-10--génération-pédagogique)
- [11. Architecture Backend](#-11--architecture-backend)
- [12. Architecture Frontend](#-12--architecture-frontend)
- [13. Modèle de données](#-13--modèle-de-données)
- [14. API REST](#-14--api-rest)
- [15. Installation et configuration](#-15--installation-et-configuration)
- [16. Exécution de l'application](#-16--exécution-de-lapplication)
- [17. Sécurité](#-17--sécurité)
- [18. Tests et validation](#-18--tests-et-validation)
- [19. Limites techniques](#-19--limites-techniques)
- [20. Perspectives d'évolution](#-20--perspectives-dévolution)
- [21. Interface et illustrations](#-21--interface-et-illustrations)
- [22. Auteur](#-22--auteur)

---

# 01 — Vision du projet

**Mo3allimAI** est une plateforme d'assistance pédagogique qui exploite l'intelligence artificielle générative et les techniques de recherche documentaire augmentée (RAG) pour accompagner les enseignants dans la préparation de leurs activités pédagogiques.

L'idée centrale est de dépasser la simple génération de contenu par un modèle de langage : la production pédagogique doit pouvoir s'appuyer sur des ressources documentaires, des connaissances structurées et des objectifs d'apprentissage.

La plateforme combine ainsi deux dimensions complémentaires :

- **Une dimension documentaire :** exploiter des documents pédagogiques pour retrouver des informations pertinentes et contextualisées.
- **Une dimension générative :** transformer les connaissances récupérées et les consignes de l'enseignant en ressources pédagogiques adaptées.

L'objectif est de proposer un environnement dans lequel l'enseignant peut mobiliser ses ressources et bénéficier d'une assistance intelligente tout au long de la préparation pédagogique.

# 02 — Problématique et objectifs

## La problématique

La préparation de ressources pédagogiques demande du temps et implique plusieurs opérations : consulter des documents, identifier les notions importantes, définir des objectifs d'apprentissage, construire des exercices et adapter leur difficulté.

La génération directe par un LLM présente également certaines limites :

- Risque de produire des informations non présentes dans les ressources de référence.
- Difficulté à conserver une cohérence avec le contenu pédagogique étudié.
- Adaptation parfois insuffisante au niveau linguistique et pédagogique.
- Absence de garantie de qualité dans les exercices générés.

## L'approche proposée

Mo3allimAI adopte une approche combinant récupération documentaire, génération par LLM et validation des contenus.

Les principaux objectifs sont :

1. Faciliter l'exploitation de documents pédagogiques.
2. Améliorer la contextualisation des réponses générées.
3. Produire des exercices et des activités adaptés aux besoins des enseignants.
4. Structurer les contenus selon des objectifs pédagogiques.
5. Exploiter des mécanismes de recherche sémantique et lexicale.
6. Renforcer la qualité linguistique des contenus, notamment en arabe.

# 03 — Fonctionnalités principales

## Assistance pédagogique intelligente

La plateforme expose plusieurs services dédiés à la génération et à l'adaptation de ressources pédagogiques.

| Fonctionnalité                | Description                                                                |
| ----------------------------- | -------------------------------------------------------------------------- |
| Génération d'exercices        | Création d'exercices à partir d'une consigne pédagogique.                  |
| Recherche d'exercices         | Recherche de ressources et d'exercices dans les connaissances disponibles. |
| Adaptation d'exercices        | Transformation d'exercices existants selon les besoins pédagogiques.       |
| Génération de plans de leçons | Construction de séquences pédagogiques structurées.                        |
| Génération d'activités        | Production d'activités adaptées à un contexte d'apprentissage.             |
| Génération de cours           | Création de contenus de cours assistée par IA.                             |
| Assistant conversationnel     | Interaction avec l'assistant via une communication en streaming.           |

## Gestion des connaissances documentaires

Le système comprend un pipeline documentaire permettant de transformer les documents en connaissances exploitables par le moteur de recherche.

Ses principales opérations sont :

- Extraction du contenu documentaire.
- Reconnaissance optique de caractères (OCR).
- Nettoyage et normalisation du texte.
- Découpage en segments sémantiques.
- Calcul des représentations vectorielles.
- Indexation et récupération des connaissances.

## Assistance multilingue

Le pipeline documentaire et linguistique intègre des mécanismes adaptés au traitement de contenus en arabe et en anglais.

L'extraction OCR utilise notamment EasyOCR avec les langues `ar` et `en`. Un service spécifique intervient également dans la révision linguistique des contenus arabes générés.

---

# 04 — Architecture globale

Mo3allimAI repose sur une architecture modulaire organisée autour de trois grands ensembles :

1. Une interface utilisateur développée avec React et TypeScript.
2. Un backend FastAPI responsable des traitements métier, de la gestion des données et de l'orchestration des services IA.
3. Une infrastructure documentaire et IA regroupant les mécanismes d'extraction, d'indexation, de recherche et de génération.

## Architecture fonctionnelle

```mermaid
flowchart TB
    U["Enseignant"]

    subgraph FRONT["Frontend — React / TypeScript"]
        UI["Interface utilisateur"]
        AUTH["Authentification"]
        PED["Fonctionnalités pédagogiques"]
        CHAT["Assistant conversationnel"]
    end

    subgraph BACK["Backend — FastAPI"]
        API["API REST"]
        SERVICES["Services métier"]
        EX["Génération et adaptation"]
        RAG["Orchestration RAG"]
    end

    subgraph KNOW["Gestion des connaissances"]
        DOC["Extraction documentaire"]
        CLEAN["Nettoyage"]
        CHUNK["Chunking"]
        EMB["Embeddings Qwen3"]
        QDRANT[("Qdrant")]
        RET["Recherche hybride"]
        RERANK["Reranking optionnel"]
    end

    LLM["LLM OpenAI-compatible"]
    DB[("Base de données SQLAlchemy")]
    REVIEW["Révision linguistique arabe"]

    U --> UI
    UI --> AUTH
    UI --> PED
    UI --> CHAT

    AUTH --> API
    PED --> API
    CHAT --> API

    API --> SERVICES
    SERVICES --> DB
    SERVICES --> EX
    EX --> RAG

    DOC --> CLEAN --> CHUNK --> EMB --> QDRANT
    RAG --> RET
    QDRANT --> RET
    RET --> RERANK
    RERANK --> RAG

    RAG --> LLM
    LLM --> REVIEW
    REVIEW --> API
    API --> UI
```

*Le diagramme représente les principaux composants identifiés. Le reranking est optionnel et son activation dépend de la configuration.*

## Cycle général d'une requête

1. L'enseignant formule une demande depuis l'interface.
2. Le frontend transmet la requête au backend.
3. Le backend identifie le service métier concerné.
4. Le système récupère les informations documentaires pertinentes lorsque le workflow le nécessite.
5. Le LLM réalise la génération à partir des consignes et du contexte disponible.
6. Les mécanismes de validation et de révision interviennent selon le type de génération.
7. Le résultat est retourné à l'interface.

---

# 05 — Environnement technologique

| Domaine          | Technologies               | Rôle                                    |
| ---------------- | -------------------------- | --------------------------------------- |
| Frontend         | React 19                   | Construction de l'interface utilisateur |
| Langage frontend | TypeScript                 | Structuration et typage du code         |
| Build            | Vite                       | Développement et compilation            |
| Styling          | Tailwind CSS               | Mise en forme de l'interface            |
| Animations       | Framer Motion              | Animations et transitions               |
| Backend          | Python                     | Logique applicative                     |
| API              | FastAPI                    | Exposition des services                 |
| ORM              | SQLAlchemy                 | Persistance et accès aux données        |
| Migrations       | Alembic                    | Évolution du schéma de données          |
| Extraction       | Docling                    | Analyse et structuration documentaire   |
| OCR              | EasyOCR                    | Reconnaissance de texte                 |
| Embeddings       | Qwen3-Embedding-0.6B       | Représentation vectorielle des textes   |
| Vector Database  | Qdrant                     | Indexation et recherche vectorielle     |
| Reranking        | Qwen3-Reranker-0.6B        | Réévaluation optionnelle des résultats  |
| Génération       | Provider OpenAI-compatible | Interaction avec le LLM                 |

---

# 06 — Organisation du projet

Le dépôt contient une application frontend et un backend Python distincts.

Les principaux composants identifiés sont organisés autour des responsabilités suivantes :

| Composant                  | Responsabilité                         |
| -------------------------- | -------------------------------------- |
| `src/`                     | Ressources et composants frontend      |
| `src/assets/`              | Illustrations et ressources graphiques |
| `backend/`                 | Application serveur Python             |
| `backend/app/`             | Code applicatif FastAPI                |
| `backend/requirements.txt` | Dépendances Python                     |
| `backend/alembic.ini`      | Configuration des migrations           |
| `package.json`             | Scripts et dépendances frontend        |

### Organisation fonctionnelle du backend

Les modules techniques identifiés comprennent notamment :

```text
backend/
│
├── app/
│   ├── main.py
│   │
│   ├── Services métier
│   │   ├── exercise_generation_service.py
│   │   ├── rag_service.py
│   │   ├── retrieval_service.py
│   │   ├── retrieval_pipeline.py
│   │   ├── document_parser_service.py
│   │   ├── document_cleaner.py
│   │   ├── document_chunker.py
│   │   └── arabic_linguistic_review_service.py
│   │
│   ├── Providers IA
│   │   ├── embedding_providers/
│   │   └── reranker_providers/
│   │
│   └── Services de données
│       └── qdrant_service.py
│
├── requirements.txt
└── alembic.ini
```

*Arborescence fonctionnelle indicative : elle présente les modules identifiés sans prétendre reproduire l'intégralité des sous-dossiers du dépôt.*

---

# 07 — Architecture du système RAG

## Retrieval-Augmented Generation

Le système RAG constitue l'un des composants techniques centraux de Mo3allimAI.

Son principe consiste à associer un mécanisme de récupération documentaire à un modèle de langage génératif.

Au lieu de s'appuyer uniquement sur les connaissances internes du LLM, le système peut récupérer des passages pertinents dans une base documentaire et les utiliser comme contexte.

Le pipeline se décompose en deux phases :

**Phase 1 — Construction de la base de connaissances**

Les documents sont extraits, nettoyés, segmentés, vectorisés et indexés.

**Phase 2 — Exploitation des connaissances**

Une requête est transformée en représentation exploitable, les passages pertinents sont récupérés et le contexte obtenu peut être transmis au modèle génératif.

## Vue détaillée du pipeline

```mermaid
flowchart TD
    A["Documents pédagogiques"] --> B["Extraction documentaire"]
    B --> C["Validation de qualité"]
    C --> D["Nettoyage du contenu"]
    D --> E["Chunking sémantique"]
    E --> F["Classification des chunks"]
    F --> G["Qwen3 Embeddings"]
    G --> H["Indexation Qdrant"]

    Q["Question de l'enseignant"] --> R["Préparation de la requête"]
    R --> S["Dense Retrieval"]
    R --> T["Sparse Retrieval"]

    H --> S
    H --> T

    S --> U["Reciprocal Rank Fusion"]
    T --> U
    U --> V["Sélection contextuelle"]
    V --> W["Reranking optionnel"]
    W --> X["Construction du contexte"]
    X --> Y["LLM"]
    Y --> Z["Révision linguistique arabe"]
    Z --> OUT["Réponse générée"]
```

---

# 08 — Traitement intelligent des documents

Le traitement documentaire est assuré par plusieurs services spécialisés.

## 8.1 Extraction documentaire

Le service `document_parser_service.py` utilise notamment :

- Docling pour l'analyse et la structuration documentaire.
- EasyOCR pour la reconnaissance optique de caractères.
- Un mécanisme de validation de la qualité de l'extraction.

Les langues OCR configurées sont :

```python
["ar", "en"]
```

Deux modes d'extraction sont identifiés :

- `full_page_ocr` : extraction basée sur la reconnaissance de la page complète.
- `pdf_text` : exploitation du texte disponible dans le PDF.

Un validateur `ExtractionQualityValidator` permet d'évaluer la qualité du contenu extrait.

Les paramètres identifiés comprennent notamment :

| Paramètre                | Valeur |
| ------------------------ | -----: |
| Seuil de haute confiance |   0.85 |
| Seuil intermédiaire      |   0.60 |
| Qualité minimale         |   0.65 |
| Ratio OCR plein page     |   0.60 |

## 8.2 Nettoyage documentaire

Le module `document_cleaner.py` est responsable du nettoyage du contenu extrait.

Cette étape intervient avant la segmentation afin de préparer un texte exploitable par les mécanismes de recherche.

## 8.3 Chunking sémantique

Le découpage est réalisé avec le `HybridChunker` de Docling.

Le système utilise un tokenizer Hugging Face :

```text
bert-base-multilingual-cased
```

Configuration identifiée :

| Paramètre                  |                       Valeur |
| -------------------------- | ---------------------------: |
| Taille maximale d'un chunk |                   480 tokens |
| Tokenizer                  | bert-base-multilingual-cased |
| Outil de segmentation      |        Docling HybridChunker |

Le découpage prend en considération plusieurs unités structurelles :

- Paragraphes.
- Phrases.
- Cellules de tableaux.
- Mots.

Chaque chunk peut être associé à un contexte documentaire :

```text
[Document: titre]
[Section: chemin]
[texte du segment]
```

### Classification qualitative

Le système distingue trois catégories :

| Catégorie         | Signification                               |
| ----------------- | ------------------------------------------- |
| `VALID_SEMANTIC`  | Segment exploitable sémantiquement          |
| `LOW_INFORMATION` | Segment contenant peu d'informations utiles |
| `CORRUPTED`       | Segment présentant une qualité insuffisante |

Cette classification permet de distinguer les segments selon leur qualité avant leur exploitation.

---

# 09 — Recherche hybride et récupération contextuelle

Mo3allimAI intègre une approche de récupération documentaire qui combine recherche vectorielle et recherche lexicale.

## 9.1 Embeddings

Le fournisseur identifié est :

```text
Qwen/Qwen3-Embedding-0.6B
```

Il transforme les textes et les requêtes en vecteurs numériques.

| Configuration         |               Valeur |
| --------------------- | -------------------: |
| Modèle                | Qwen3-Embedding-0.6B |
| Dimension vectorielle |                 1024 |
| Batch size            |                    8 |
| Longueur maximale     |          1024 tokens |
| Device                |                 auto |

## 9.2 Indexation avec Qdrant

Les vecteurs sont stockés dans Qdrant.

| Élément            | Configuration                |
| ------------------ | ---------------------------- |
| Service            | Qdrant                       |
| Adresse configurée | `http://localhost:6333`      |
| Collection         | `knowledge_chunks`           |
| Vecteurs           | Dense                        |
| Index lexical      | `lexical_sparse` (optionnel) |

Qdrant permet de conserver les représentations vectorielles et les informations associées aux segments documentaires.

## 9.3 Retrieval hybride

La recherche hybride associe deux mécanismes complémentaires :

**Dense Retrieval**

Recherche des passages proches de la requête selon leur représentation sémantique.

**Sparse Retrieval**

Recherche fondée sur les caractéristiques lexicales et les termes présents dans les documents.

Cette combinaison permet de prendre en compte à la fois la proximité conceptuelle et les correspondances textuelles.

## 9.4 Fusion des résultats — RRF

Le profil `validated_h6` utilise le Reciprocal Rank Fusion pour combiner les classements issus des deux mécanismes de recherche.

Le principe repose sur :

[
RRF(d)=\sum\_{r \in R}\frac{1}{k+rank_r(d)}
]

Où :

- (d) représente un document.
- (R) représente les classements à fusionner.
- (rank_r(d)) représente le rang du document dans un classement.
- (k) est un paramètre de fusion.

Configuration identifiée :

| Paramètre                     |      Valeur |
| ----------------------------- | ----------: |
| Dense Top-K                   |          20 |
| Sparse Top-K                  |          20 |
| RRF K                         |          60 |
| Composition pool              |          20 |
| Top-K final                   |           5 |
| Maximum de chunks de contexte |           6 |
| Budget contextuel             | 1800 tokens |

## 9.5 Profils de récupération

Le pipeline expose trois profils :

| Profil         | Description                                                  |
| -------------- | ------------------------------------------------------------ |
| `legacy`       | Profil historique et profil par défaut                       |
| `hybrid`       | Profil de récupération hybride                               |
| `validated_h6` | Profil utilisant la recherche dense, sparse et la fusion RRF |

Le profil utilisé dépend de la configuration du système.

## 9.6 Reranking

Un mécanisme de reranking est également disponible.

Il repose sur :

```text
Qwen/Qwen3-Reranker-0.6B
```

Son rôle est de réévaluer la pertinence des passages récupérés par rapport à la requête.

**Important :** le reranking est désactivé par défaut dans la configuration identifiée :

```python
rag_reranker_enabled = False
```

Il ne faut donc pas considérer son exécution comme systématique.

---

# 10 — Génération pédagogique

La génération des ressources pédagogiques est principalement orchestrée par :

```text
exercise_generation_service.py
```

Contrairement à une approche où le RAG serait systématiquement responsable de la génération, le système utilise le LLM comme moteur principal de production, tandis que le RAG sert de référence documentaire lorsque le workflow le prévoit.

## 10.1 Planification pédagogique

Le système intègre un `PedagogicalPlanner`.

Il organise la progression pédagogique selon deux phases identifiées :

1. Guided : phase guidée.
2. Productive : phase de production.

Cette organisation permet de structurer la génération autour d'une progression d'apprentissage.

## 10.2 Validation des exercices

Un composant `ExerciseValidator` intervient pour vérifier les contenus générés.

Le système prévoit également un mécanisme de régénération ciblée et bornée.

```mermaid
flowchart TD
    A["Demande pédagogique"] --> B["Analyse de la consigne"]
    B --> C["PedagogicalPlanner"]
    C --> D["Phase guidée"]
    D --> E["Phase productive"]
    E --> F["Génération par LLM"]
    F --> G["ExerciseValidator"]
    G --> H{"Contenu valide ?"}
    H -->|Oui| I["Résultat final"]
    H -->|Non| J["Régénération ciblée"]
    J --> F
```

La régénération est limitée par `MAX_REGENERATION_ATTEMPTS`, afin d'éviter les boucles de correction sans limite.

## 10.3 Origine des ressources

Le système distingue plusieurs statuts :

| Statut            | Signification                                           |
| ----------------- | ------------------------------------------------------- |
| `kb_original`     | Ressource provenant de la base de connaissances         |
| `adapted_from_kb` | Ressource adaptée à partir d'une ressource documentaire |
| `ai_generated`    | Ressource produite par le modèle IA                     |

Cette distinction permet de mieux identifier l'origine des ressources pédagogiques.

## 10.4 Révision linguistique arabe

Le module :

```text
arabic_linguistic_review_service.py
```

intervient dans la révision linguistique des contenus en arabe.

Le service comprend notamment :

- Un mécanisme de révision.
- Un fallback optionnel.
- Un maximum de deux tentatives.

Il complète le processus de génération en apportant une étape spécifique de contrôle linguistique.

---

# 11 — Architecture Backend

Le backend est construit avec FastAPI et Python.

Il assure la coordination entre les fonctionnalités pédagogiques, les services documentaires, les fournisseurs IA et la persistance des données.

## Principaux services identifiés

| Module                                | Responsabilité                          |
| ------------------------------------- | --------------------------------------- |
| `document_parser_service.py`          | Extraction et validation documentaire   |
| `document_cleaner.py`                 | Nettoyage du contenu                    |
| `document_chunker.py`                 | Segmentation des documents              |
| `qdrant_service.py`                   | Interaction avec Qdrant                 |
| `retrieval_pipeline.py`               | Orchestration de la récupération        |
| `retrieval_service.py`                | Gestion de la récupération contextuelle |
| `rag_service.py`                      | Service de génération augmentée         |
| `exercise_generation_service.py`      | Génération et validation des exercices  |
| `arabic_linguistic_review_service.py` | Révision linguistique arabe             |

## Providers IA

Le système sépare les fournisseurs de modèles de leurs usages dans les services métier.

Cette organisation permet notamment de distinguer :

- Le fournisseur d'embeddings.
- Le fournisseur de reranking.
- Le fournisseur de génération.

Cette séparation facilite la maintenance et l'évolution des composants IA.

---

# 12 — Architecture Frontend

L'interface utilisateur est développée avec React 19 et TypeScript.

Les principales technologies identifiées sont :

- React pour la construction de l'interface.
- TypeScript pour le typage.
- Vite pour le développement et le build.
- Tailwind CSS pour la mise en forme.
- Framer Motion pour les animations.

Le frontend assure notamment :

- La présentation des fonctionnalités pédagogiques.
- Les interactions avec les services backend.
- L'accès aux fonctionnalités d'assistance IA.
- L'affichage des contenus générés.
- Les interactions avec le système d'authentification.

Les scripts de développement sont définis dans `package.json`.

---

# 13 — Modèle de données

La persistance des données repose sur SQLAlchemy et les migrations Alembic.

Les entités identifiées couvrent plusieurs domaines fonctionnels.

| Entité                      | Domaine                                 |
| --------------------------- | --------------------------------------- |
| `users`                     | Utilisateurs                            |
| `knowledge_documents`       | Documents de la base de connaissances   |
| `knowledge_chunks`          | Segments documentaires                  |
| `knowledge_processing_jobs` | Traitements documentaires               |
| `teacher_library_documents` | Documents de la bibliothèque enseignant |
| `teacher_library_chunks`    | Segments de la bibliothèque enseignant  |
| `teacher_saved_resources`   | Ressources sauvegardées                 |
| `teacher_activities`        | Activités pédagogiques                  |
| `assistant_conversations`   | Conversations de l'assistant            |
| `assistant_messages`        | Messages                                |
| `assistant_message_sources` | Sources associées aux messages          |
| `cefr_levels`               | Niveaux CECRL                           |
| `cefr_scales`               | Échelles de compétences                 |
| `cefr_descriptors`          | Descripteurs de compétences             |
| `cefr_descriptor_sources`   | Sources des descripteurs                |

### Organisation conceptuelle

```mermaid
flowchart TB
    USER["users"]

    USER --> LIB["teacher_library_documents"]
    LIB --> LIBCH["teacher_library_chunks"]

    USER --> RES["teacher_saved_resources"]
    USER --> ACT["teacher_activities"]

    USER --> CONV["assistant_conversations"]
    CONV --> MSG["assistant_messages"]
    MSG --> SRC["assistant_message_sources"]

    KD["knowledge_documents"] --> KC["knowledge_chunks"]
    KJ["knowledge_processing_jobs"]

    CEFR["cefr_levels"]
    CEFR --> SCALE["cefr_scales"]
    SCALE --> DESC["cefr_descriptors"]
    DESC --> DSRC["cefr_descriptor_sources"]
```

*Ce diagramme représente les regroupements fonctionnels. Les relations exactes et les cardinalités doivent être consultées dans les modèles SQLAlchemy.*

---

# 14 — API REST

Le backend expose des endpoints FastAPI organisés par domaine fonctionnel.

## Authentification

| Méthode | Endpoint         | Fonction                               |
| ------- | ---------------- | -------------------------------------- |
| POST    | `/auth/register` | Inscription                            |
| POST    | `/auth/login`    | Connexion                              |
| POST    | `/auth/token`    | Obtention d'un jeton                   |
| GET     | `/auth/me`       | Informations de l'utilisateur connecté |

## Services pédagogiques et IA

| Endpoint                    | Fonction                               |
| --------------------------- | -------------------------------------- |
| `/ai/exercises/generate`    | Génération d'exercices                 |
| `/ai/exercises/search`      | Recherche d'exercices                  |
| `/ai/exercises/adapt`       | Adaptation d'exercices                 |
| `/ai/lesson-plans/generate` | Génération de plans de leçons          |
| `/ai/activities/generate`   | Génération d'activités                 |
| `/ai/courses/generate`      | Génération de cours                    |
| `/assistant/chat/stream`    | Assistant conversationnel en streaming |

Les méthodes HTTP, paramètres, schémas de requête et réponses doivent être consultés dans les déclarations FastAPI correspondantes.

---

# 15 — Installation et configuration

## Prérequis

Avant de commencer, installer :

- Python 3.12 ou version compatible avec les dépendances.
- Node.js.
- pnpm.
- Qdrant.
- Un accès au fournisseur LLM configuré pour le projet.

## 15.1 Récupération du dépôt

```bash
git clone <URL_DU_DEPOT>
cd Mo3allimAI
```

Remplacer `<URL_DU_DEPOT>` par l'adresse réelle du dépôt GitHub.

## 15.2 Configuration du backend

Sous Windows CMD :

```cmd
cd backend

py -m venv .venv

.venv\Scripts\activate

pip install -r requirements.txt
```

Configurer ensuite les variables d'environnement à partir du fichier d'exemple s'il est présent :

```cmd
copy .env.example .env
```

Si ce fichier n'existe pas, consulter les paramètres réellement attendus par l'application avant de créer le fichier de configuration.

## 15.3 Migrations

```cmd
alembic upgrade head
```

Cette commande applique les migrations définies par Alembic.

## 15.4 Configuration du frontend

Depuis la racine du projet :

```bash
pnpm install
```

---

# 16 — Exécution de l'application

L'application nécessite le démarrage des services dont dépendent les fonctionnalités utilisées.

## 16.1 Démarrer Qdrant

Si Qdrant est installé et configuré localement, démarrer son service et vérifier son accessibilité à l'adresse :

```text
http://localhost:6333
```

## 16.2 Lancer le backend

Dans un terminal :

```cmd
cd backend

.venv\Scripts\activate

uvicorn app.main:app --reload
```

## 16.3 Lancer le frontend

Dans un autre terminal, à la racine :

```bash
pnpm dev
```

Vite démarre le serveur de développement selon la configuration du projet.

## 16.4 Compilation du frontend

Pour produire le build frontend :

```bash
pnpm build
```

---

# 17 — Sécurité

La gestion de l'authentification s'appuie sur des mécanismes de jetons JWT.

Les paramètres identifiés comprennent :

| Paramètre           | Valeur           |
| ------------------- | ---------------- |
| Algorithme JWT      | HS256            |
| Expiration du jeton | 30 minutes       |
| Clé secrète         | `jwt_secret_key` |

### Bonnes pratiques

- Conserver les secrets dans des variables d'environnement.
- Ne jamais publier les clés API dans le dépôt.
- Utiliser une clé JWT forte et propre à chaque environnement.
- Éviter de versionner les fichiers `.env`.
- Vérifier les mécanismes de protection des routes.
- Utiliser HTTPS en environnement de production.

La présence de ces paramètres ne constitue pas, à elle seule, un audit complet de sécurité.

---

# 18 — Tests et validation

La validation d'un système combinant génération IA et recherche documentaire nécessite plusieurs niveaux de contrôle.

Les composants du projet comprennent notamment :

- `ExtractionQualityValidator` pour la qualité de l'extraction.
- Les classifications de qualité des chunks.
- `ExerciseValidator` pour la validation des exercices.
- La régénération ciblée et bornée.
- La révision linguistique arabe.

Ces mécanismes correspondent à des contrôles intégrés dans les traitements.

Ils ne doivent pas être confondus avec une mesure globale de qualité ou une campagne complète de tests automatisés.

Les commandes de tests doivent être adaptées aux outils réellement présents dans le dépôt.

---

# 19 — Limites techniques

Plusieurs éléments doivent être pris en compte lors de l'exploitation du système :

- La qualité de la génération dépend de la qualité des documents et du contexte récupéré.
- Les documents contenant des scans ou des mises en page complexes peuvent nécessiter une extraction OCR.
- Les modèles d'embeddings et de reranking nécessitent des ressources de calcul.
- Le reranking est désactivé par défaut.
- Les profils de récupération peuvent produire des résultats différents.
- La qualité linguistique nécessite une validation adaptée à la langue et au contexte pédagogique.
- La génération par LLM ne garantit pas automatiquement l'exactitude pédagogique des contenus.

Ces limites constituent des points importants pour l'évaluation et l'évolution de la plateforme.

---

# 20 — Perspectives d'évolution

Plusieurs axes peuvent être envisagés pour enrichir le projet :

**Amélioration du RAG**

- Évaluation comparative des profils de récupération.
- Optimisation du chunking documentaire.
- Analyse de l'impact du reranking.
- Amélioration de la pertinence des passages récupérés.

**Évaluation de la génération**

- Constitution d'un jeu de données de référence.
- Évaluation de la cohérence pédagogique.
- Évaluation de la fidélité aux sources documentaires.
- Mesure de la qualité linguistique en arabe.

**Évolution de la plateforme**

- Enrichissement des fonctionnalités de suivi pédagogique.
- Amélioration de l'expérience utilisateur.
- Renforcement des mécanismes de sécurité.
- Optimisation des performances et de la scalabilité.

---


# 22 — Auteur

**Mo3allimAI** — Projet d'assistance pédagogique intelligente.

Développement et contributions :

**Sehli Asia**

Projet réalisé dans le cadre d'une expérience de développement en intelligence artificielle chez Sanad Global Solutions.

---

\<p align="center">
&#x20; \<strong>Mo3allimAI\</strong>
&#x20; \<br/>
&#x20; Transformer les connaissances documentaires en ressources pédagogiques exploitables.
&#x20; \<br/>\<br/>
&#x20; \<em>L'intelligence artificielle comme partenaire de l'enseignant.\</em>
\</p>
