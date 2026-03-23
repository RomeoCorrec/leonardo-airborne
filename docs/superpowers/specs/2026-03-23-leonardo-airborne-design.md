# Design Spec — Leonardo Airborne Object Recognition Challenge

**Date** : 2026-03-23
**Statut** : Approuvé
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
`OpenImagesObjectDetectionAP` — variante du mAP style Open Images.
Format de soumission :
```
ImageId,PredictionString
abc123,GroundVehicle 0.91 0.12 0.34 0.18 0.41 Human 0.78 0.55 0.60 0.58 0.65
```
Coordonnées `x1 y1 x2 y2` normalisées (0–1).

### Environnement d'exécution
- **Pas de GPU local** — entraînement et inférence sur Kaggle T4 (16 GB VRAM, 9h/session)
- Développement local CPU uniquement (scripts, conversions, EDA)
- Modèles uploadés comme Kaggle Dataset (jusqu'à 100 GB) et importés dans le notebook d'inférence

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
- 26 annotations avec coords > 1.1 (artefacts panoramiques → filtrées)

---

## 3. Architecture globale

```
data/
├── train/              images PNG
├── test/               images PNG
├── train.csv           ImageId, class, bbox
└── sample_submission.csv

src/
├── dataset.py          DataLoader + conversion YOLO format
├── train.py            Entraînement YOLOv11 (Ultralytics)
├── infer.py            Inférence SAHI sur test set
├── evaluate.py         mAP OpenImages local
├── postprocess.py      WBF, NMS, format submission
└── utils.py            Conversions bbox, visualisation

notebooks/              Kaggle notebooks (training + inference)
configs/                YAML dataset + hyperparams
runs/                   Checkpoints, logs CSV
docs/
```

---

## 4. Pipeline de données

### Conversion YOLO
`x1 y1 x2 y2` normalisés → `cx cy w h` normalisés (format Ultralytics).
Structure générée :
```
datasets/yolo/
├── images/train/   symlinks ou copies
├── images/val/
├── labels/train/   .txt par image (une ligne par objet)
└── labels/val/
```

### Split train/val
- Stratifié par `ImageId` sur la **classe dominante** de l'image
- 90% train (~15 900 images) / 10% val (~1 780 images)
- Les 275 images sans annotation incluses dans le train

### Augmentations
| Augmentation | Paramètre | Justification |
|---|---|---|
| Mosaic 4-image | p=1.0 | Standard YOLO, densifie les objets |
| Flip horizontal | p=0.5 | Vue aérienne symétrique |
| Flip vertical | p=0.5 | Vue aérienne symétrique |
| Rotation aléatoire | ±15° | Aéronefs à tout angle |
| HSV jitter | hue±5%, sat±70%, val±40% | Conditions lumière/météo |
| Random scale | 0.5–1.5× | Multi-altitude |
| Copy-paste | p=0.3 | Classes rares (Drone, Helicopter, Aircraft) |
| Blur/noise | p=0.1 | Conditions dégradées |
| **Pas de** MixUp/CutMix | — | Nuisible sur très petits objets |

---

## 5. Stratégie d'entraînement

### Phase 1 — Baseline (semaines 1–2)
**Modèle** : YOLOv11m (25M params, poids COCO)

```yaml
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
patience:      20    # early stopping
```

### Phase 2 — Haute résolution + TTA (semaines 3–6)
- Fine-tuning à imgsz=1024 depuis le meilleur checkpoint Phase 1
- TTA : flip H, flip V, scale ×0.83, scale ×1.17 → WBF sur 5 prédictions

### Phase 3 — Ensemble (semaines 6–12)
- Entraînement YOLOv11l (second modèle, plus grand)
- RT-DETR-L (ResNet-101, ~8h sur T4) comme troisième membre
- Ensemble final : `WBF(YOLOv11m, YOLOv11l, RT-DETR-L)` pondéré [0.4, 0.35, 0.25]

### Métriques de suivi
- `mAP@0.5` et `mAP@0.5:0.95` sur val set local
- Loss : box, cls, dfl (train + val)
- Cible avant soumission : OpenImagesAP ≥ 0.6 en local
- Logs sauvegardés en CSV dans `runs/`

---

## 6. Inférence SAHI

SAHI (Slicing Aided Hyper Inference) est indispensable : à imgsz=640, les objets médians sont réduits à ~17 px, sous le seuil de détection fiable. SAHI opère à résolution native.

**Configuration**
```python
tile_size:      640
overlap_ratio:  0.2      # 20% overlap entre tiles
conf_threshold: 0.25     # seuil bas, WBF filtrera
postprocess:    NMM      # Non-Maximum Merging
```

**Post-processing**
1. SAHI → prédictions multi-tiles → fusion NMM globale
2. WBF (Weighted Box Fusion) : conserve les boxes superposées par pondération de score
3. Filtrage final conf > 0.35 (ajusté sur val set OpenImagesAP)

---

## 7. Workflow de soumission

### Séquence de runs (5 max/jour)
| Run | Configuration | Objectif |
|---|---|---|
| 1 | YOLOv11m, imgsz=640, sans SAHI | Score de référence |
| 2 | + SAHI | Mesurer le gain |
| 3 | + WBF + seuil optimisé | Affinage |
| 4 | imgsz=1024 + TTA | Meilleur modèle Phase 2 |
| 5+ | Ensemble YOLOv11m + YOLOv11l (+ RT-DETR-L) | Score final |

### Workflow modèle → Kaggle
1. Entraîner sur Kaggle → sauvegarder `best.pt`
2. Uploader `best.pt` comme **Kaggle Dataset** privé
3. Notebook d'inférence importe le dataset + lance SAHI
4. Output : `submission.csv` → soumission directe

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
| SAHI plutôt que multi-scale nativement | Plus efficace à l'inférence pour les micro-objets |
| WBF plutôt que NMS | Préserve les détections sur objets denses (groupe d'humains) |
| RT-DETR-L uniquement (pas Co-DETR) | Co-DETR dépasse la VRAM T4 disponible |
| Pas de pseudo-labeling Phase 1 | Risque de confirmation bias sur faux positifs |
