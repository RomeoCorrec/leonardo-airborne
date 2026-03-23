# Design Spec — Leonardo Airborne Object Recognition Challenge

**Date** : 2026-03-23
**Statut** : Approuvé (v3)
**Deadline compétition** : 2026-06-23

---

## 1. Contexte & contraintes

### Compétition
- **Organisateur** : Leonardo (défense/aérospatial)
- **Prix** : $50 000 USD
- **Équipe** : max 5 membres · max 5 soumissions/jour
- **Soumission** : Kernel-only (notebooks Kaggle uniquement)
- **Objectif** : détecter et classifier des objets dans des scènes aériennes très variées

### Métrique d'évaluation
`OpenImagesObjectDetectionAP` — variante du mAP style Open Images (≠ COCO mAP).

Différences clés vs COCO mAP :
- Les images où la classe n'est pas annotée sont **exclues** du calcul (pas comptées comme misses)
- IoU matching sémantique différent
- **`evaluate.py` doit implémenter OpenImagesAP, pas COCO mAP** — c'est le signal canonique pour toute décision (checkpoint, seuil, early stopping)

Format de soumission :
```
ImageId,PredictionString
abc123,GroundVehicle 0.91 0.12 0.34 0.18 0.41 Human 0.78 0.55 0.60 0.58 0.65
```
Coordonnées `x1 y1 x2 y2` normalisées (0–1).

### Note leaderboard public
Le test set public ne contient que 3 images → variance leaderboard extrêmement haute. **Les scores val locaux (OpenImagesAP sur ~1 780 images) sont le signal principal pour toutes les décisions d'itération.** Le leaderboard public ne sert qu'à vérifier l'absence de bug de soumission.

### Environnement d'exécution
- **Pas de GPU local** — entraînement et inférence sur Kaggle T4 (16 GB VRAM, 9h/session)
- Développement local CPU uniquement (scripts, conversions, EDA)
- Modèles uploadés comme Kaggle Dataset (jusqu'à 100 GB) et importés dans le notebook d'inférence
- **Reprise de session** : tout entraînement utilise `resume=True` (Ultralytics) si interrompu ; `last.pt` persisté dans le Kaggle Dataset entre sessions

---

## 2. Données

| | |
|---|---|
| Train images | 17 681 (tailles variables : 960–2140 × 540–1530 px) |
| Train avec annotations | 17 406 (275 images background) |
| Test public | 3 images (test set privé évalué côté Kaggle) |
| Annotations totales | 72 319 |
| Format labels | `ImageId, class, bbox` (x1 y1 x2 y2 normalisés) |

### Classes (7) — fortement déséquilibrées
| Classe | Annotations | % |
|---|---|---|
| GroundVehicle | 25 974 | 35.9% |
| Human | 13 828 | 19.1% |
| Obstacle | 13 224 | 18.3% |
| Ship | 13 100 | 18.1% |
| Drone | 2 494 | 3.4% |
| Aircraft | 2 190 | 3.0% |
| Helicopter | 1 509 | 2.1% |

### Caractéristique critique : objets très petits
- **Médiane bbox** : ~37 × 43 px sur image ~1350 × 800 px
- **p5 area** : 0.000087 image area (~12 px de large)
- **p95 area** : 0.058 image area (~315 × 267 px)
- Moyenne 4.15 objets/image, max 359
- 26 annotations avec coords > 1.1 (artefacts panoramiques → filtrées à la conversion)

---

## 3. Architecture globale

```
data/                       (ignoré par git — .gitignore)
├── train/
├── test/
├── train.csv
└── sample_submission.csv

datasets/yolo/              (généré par dataset.py — ignoré par git)
├── images/train/
├── images/val/
├── labels/train/
└── labels/val/

src/
├── dataset.py          Conversion train.csv → format YOLO, split train/val
├── train.py            Entraînement YOLOv11 (Ultralytics)
├── infer.py            Inférence SAHI sur test set
├── evaluate.py         OpenImagesObjectDetectionAP local (signal canonique)
├── postprocess.py      NMM intra-SAHI (mode unique) ou WBF inter-modèles (ensemble) → filtrage conf → CSV
└── utils.py            Conversions bbox, visualisation, threshold search

notebooks/              Kaggle notebooks (training + inference)
configs/
├── dataset.yaml        Chemins + noms de classes YOLO
├── phase1.yaml         Hyperparams Phase 1
└── phase2.yaml         Hyperparams Phase 2
runs/                   Checkpoints, logs CSV (ignoré par git)
docs/
```

---

## 4. Pipeline de données

### Conversion YOLO
`x1 y1 x2 y2` normalisés → `cx cy w h` normalisés (format Ultralytics).
- Les 26 annotations avec coords > 1.1 sont filtrées avant conversion
- Les 275 images background génèrent un fichier `.txt` **vide** (zero-byte) — requis par Ultralytics pour les négatifs
- Les images background vont en `train/` uniquement (jamais en `val/`)

### Split train/val
- Split par `ImageId` (pas par annotation), **stratifié sur la classe dominante** de l'image
- Classe dominante = classe avec le plus d'annotations dans l'image
- **Tiebreaker** : en cas d'égalité, classe avec la fréquence globale la plus basse (favorise les classes rares)
- 90% train (~15 900 images) / 10% val (~1 780 images)
- Split fixé avec `random_state=42` pour reproductibilité

### Augmentations
| Augmentation | Paramètre | Justification |
|---|---|---|
| Mosaic 4-image | p=1.0 | Standard YOLO, densifie les objets |
| Flip horizontal | p=0.5 | Vue aérienne symétrique |
| Flip vertical | p=0.5 | Vue aérienne symétrique |
| Rotation aléatoire | ±15° | Aéronefs à tout angle |
| HSV jitter | hue±5%, sat±70%, val±40% | Conditions lumière/météo |
| Random scale | 0.5–1.5× | Multi-altitude |
| Copy-paste (global) | p=0.3 | Augmente la densité d'objets rares |
| Blur/noise | p=0.1 | Conditions dégradées |
| **Pas de** MixUp/CutMix | — | Nuisible sur très petits objets |

> **Note copy-paste** : L'implémentation Ultralytics est globale (toutes classes). Pour cibler Drone/Helicopter/Aircraft spécifiquement, une implémentation custom sera nécessaire en Phase 2 (hors scope Phase 1).

---

## 5. Stratégie d'entraînement

### Métriques canoniques
- **Signal principal** : `OpenImagesAP` calculé par `evaluate.py` sur val set local
- **Checkpoint selection** : meilleur `OpenImagesAP` val — voir procédure ci-dessous
- **Early stopping** : Ultralytics early stopping gardé sur mAP COCO pour stopper l'entraînement ; sélection du meilleur checkpoint faite manuellement en post-training
- `mAP@0.5` et `mAP@0.5:0.95` COCO loggés pour diagnostic uniquement
- Logs sauvegardés en CSV dans `runs/`

### Procédure de sélection du checkpoint
Ultralytics sauvegarde `best.pt` selon COCO mAP — ce n'est pas notre signal cible. Procédure :
1. Entraîner avec `save_period: 10` → checkpoints `epoch10.pt`, `epoch20.pt`, etc. sauvegardés
2. Après entraînement, évaluer chaque checkpoint avec `evaluate.py` sur val set (OpenImagesAP)
3. Sélectionner manuellement le checkpoint avec le meilleur OpenImagesAP → renommer en `best_oi.pt`
4. C'est `best_oi.pt` (et non `best.pt` Ultralytics) qui est uploadé comme Kaggle Dataset et utilisé en Phase 2/inférence

### Phase 1 — Baseline (semaines 1–2)
**Modèle** : YOLOv11m (25M params, poids COCO)
**Estimation temps T4** : ~3–5 min/epoch × 100 epochs = 5–8h (tient en une session)

```yaml
# configs/phase1.yaml
model:         yolo11m.pt
imgsz:         640
batch:         16
epochs:        100
optimizer:     AdamW
lr0:           0.001
lrf:           0.01
warmup_epochs: 3
weight_decay:  0.0005
close_mosaic:  10
amp:           true
patience:      20
resume:        false   # true si reprise de session
save_period:   10      # checkpoint toutes les 10 epochs
```

### Phase 2 — Haute résolution (semaines 3–6)
Fine-tuning depuis le meilleur checkpoint Phase 1 (`best.pt`).
**VRAM** : imgsz=1024 avec batch=16 dépasse 16 GB → **batch=8** (estimation ~14 GB VRAM).
**Estimation temps T4** : ~8–12 min/epoch × 50 epochs = 6.5–10h (peut nécessiter 2 sessions)

```yaml
# configs/phase2.yaml
model:         runs/phase1/best.pt   # checkpoint Phase 1
imgsz:         1024
batch:         8                     # réduit vs Phase 1 pour tenir en VRAM
epochs:        50
optimizer:     AdamW
lr0:           0.0001                # 10× plus faible pour fine-tuning
lrf:           0.01
warmup_epochs: 0
weight_decay:  0.0005
close_mosaic:  5
amp:           true
patience:      15
resume:        false
save_period:   5
freeze:        10                    # geler les 10 premières couches
```

**TTA à l'inférence Phase 2** : flip H, flip V, scale ×0.83, scale ×1.17 → WBF sur 5 prédictions.
**SAHI tile_size Phase 2** : 1024 (aligné avec imgsz d'entraînement).

### Phase 3 — Ensemble (semaines 6–12)

**YOLOv11l** (~44M params) — batch plus faible car modèle plus grand :
```yaml
# configs/phase3_yolov11l.yaml
model:         yolo11l.pt
imgsz:         640       # Phase 3a : commencer à 640, monter à 1024 si VRAM ok
batch:         4          # imgsz=640 → ~12 GB VRAM pour YOLOv11l ; batch=2 si OOM
epochs:        100
optimizer:     AdamW
lr0:           0.001
lrf:           0.01
amp:           true
patience:      20
save_period:   10
```
> Note : imgsz=1024 + YOLOv11l est à risque OOM même à batch=4 — tester batch=2 si nécessaire.

**RT-DETR-L** — config détaillée à définir en Phase 3 ; contrainte : ~8h sur T4, peut nécessiter 2 sessions (persister `last.pt` dans Kaggle Dataset entre sessions).

**Ensemble final** : `WBF(YOLOv11m, YOLOv11l, RT-DETR-L)` — poids **initiaux** [0.4, 0.35, 0.25], **affinés par grid search sur val set OpenImagesAP** avant soumission.

---

## 6. Pipeline d'inférence

Le pipeline d'inférence est une séquence ordonnée et distincte. Les étapes diffèrent selon le mode (modèle unique vs ensemble).

### Mode modèle unique (Phase 1)

```
Image
  │
  ▼
[1] SAHI slicing
    tile_size=640, overlap_ratio=0.2
    conf_threshold=0.10   ← seuil très bas pour garder tout
  │
  ▼
[2] NMM intra-image (SAHI built-in)
    Fusion des détections de tous les tiles d'une image
    iou_threshold=0.5
  │
  ▼
[3] Filtrage conf > θ*  (grid search sur val OpenImagesAP)
  │
  ▼
[4] Format → CSV soumission
```

### Mode modèle unique + TTA (Phase 2)

```
Image
  │
  ├─► original          → SAHI(tile=1024) → NMM → boîtes A
  ├─► flip horizontal   → SAHI(tile=1024) → NMM → (flip inverse) → boîtes B
  ├─► flip vertical     → SAHI(tile=1024) → NMM → (flip inverse) → boîtes C
  ├─► scale ×0.83       → SAHI(tile=1024) → NMM → (rescale)     → boîtes D
  └─► scale ×1.17       → SAHI(tile=1024) → NMM → (rescale)     → boîtes E
  │
  ▼
[3] WBF sur A, B, C, D, E  (poids égaux = [1,1,1,1,1])
  │
  ▼
[4] Filtrage conf > θ*  (grid search sur val OpenImagesAP)
  │
  ▼
[5] Format → CSV soumission
```

### Mode ensemble (Phase 3)

```
Image
  │
  ├─► Modèle 1 (YOLOv11m) → [1] SAHI → [2] NMM → boîtes M1
  ├─► Modèle 2 (YOLOv11l) → [1] SAHI → [2] NMM → boîtes M2
  └─► Modèle 3 (RT-DETR-L) → inférence native* → boîtes M3
  │
  ▼
[3] WBF (Weighted Box Fusion)
    poids : à affiner sur val set
    iou_threshold=0.55
  │
  ▼
[4] Filtrage conf > θ* (grid search sur val set OpenImagesAP)
  │
  ▼
[5] Format → CSV soumission
```

> *RT-DETR-L : pas de support SAHI natif aussi mature — inférence à résolution native (1280px). À valider en Phase 3.

### Procédure de calibration du seuil θ*
```python
for threshold in np.arange(0.05, 0.55, 0.05):
    score = compute_openimages_ap(val_predictions, val_gt, conf_threshold=threshold)
    log(threshold, score)
best_threshold = threshold with max score
```

---

## 7. Workflow de soumission

### Séquence de runs (5 max/jour)
| Run | Configuration | Objectif |
|---|---|---|
| 1 | YOLOv11m Phase 1, sans SAHI, conf=0.25 | Score de référence |
| 2 | + SAHI (tile=640, NMM) | Mesurer le gain SAHI |
| 3 | + calibration θ* sur val | Affinage seuil |
| 4 | Phase 2 (imgsz=1024 + TTA) | Gain haute résolution |
| 5+ | Ensemble + WBF + poids affinés | Score final |

### Workflow modèle → Kaggle
1. Entraîner sur Kaggle (session T4)
2. Sauvegarder `best.pt` + `last.pt` → **Kaggle Dataset** privé (pour reprise et inférence)
3. Notebook d'inférence importe le dataset → lance pipeline inférence → génère `submission.csv`
4. Soumission directe depuis le notebook

### Git
```
main
└── feature/leonardo-challenge
    ├── feat/data-pipeline
    ├── feat/training-baseline
    ├── feat/sahi-inference
    └── feat/ensemble
```
Un commit par micro-tâche. PR vers `main` à la fin de chaque phase.

---

## 8. Décisions clés & alternatives écartées

| Décision | Raison |
|---|---|
| YOLOv11 plutôt que YOLOv8 | Plus récent, légèrement meilleur mAP à taille équivalente |
| SAHI plutôt que multi-scale natif | Plus efficace à l'inférence pour les micro-objets |
| WBF plutôt que NMS pour l'ensemble | Préserve les détections sur objets denses (groupe d'humains) |
| NMM (pas WBF) pour un seul modèle | WBF nécessite plusieurs modèles ; NMM suffit intra-SAHI |
| RT-DETR-L uniquement (pas Co-DETR) | Co-DETR dépasse la VRAM T4 disponible |
| Pas de pseudo-labeling Phase 1 | Risque de confirmation bias sur faux positifs |
| batch=8 en Phase 2 (pas 16) | imgsz=1024 × batch=16 dépasse 16 GB VRAM sur T4 |
| θ* par grid search (pas fixé) | Seuil optimal varie selon le modèle et la phase |
| Score val OpenImagesAP comme signal principal | 3 images public test → variance LB trop haute |
