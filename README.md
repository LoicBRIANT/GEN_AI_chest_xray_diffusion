# Chest X-Ray Diffusion (DDPM/DDIM Conditionnel)

Implementation d'un modele de diffusion pour la generation de radiographies pulmonaires sur le dataset Kaggle
[Chest X-Ray Pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia).


## Structure

```
GEN_AI_chest_xray_diffusion/
├── data/
│   └── chest_xray/              #Fichier de données à télécharger
├── eval/
│   └── graphes/                 # PNG/GIF generes
├── modele/
│   └── checkpoints/             # poids sauvegardes
├── notebooks/
│   ├── main_local.ipynb         # notebook local (CUDA si dispo)
│   └── main_colab.ipynb         # notebook Google Colab
├── src/
│   ├── blocks.py                # ResBlock, AttnBlock, embeddings
│   ├── dataset.py
│   ├── diffusion.py             # GaussianDiffusion, DDPM/DDIM corrects
│   ├── ema.py                   # exponential moving average
│   ├── metrics.py               
│   ├── unet.py                  # U-Net 4 niveaux + attention + CFG
│   └── visualize.py
├── .gitignore                   
├── config.yaml                  # tous les hyperparams
├── README.md
├── requirements.txt
├── sample.py                    # script CLI de generation
└── train.py                     # script CLI d'entrainement
```

## Installation (local)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```


## Donnees

Telecharger depuis Kaggle (CLI ou via le navigateur) :
```bash
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
unzip chest-xray-pneumonia.zip -d data/
# structure attendue : data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}/
```

## Entrainement

```bash
python train.py --config config.yaml
```

Tout est centralise dans `config.yaml` : architecture, schedule, batch size, EMA, CFG.
Les checkpoints sont enregistres dans `modele/checkpoints/`, les courbes et previews
dans `eval/graphes/`.

## Generation

```bash
python sample.py --ckpt modele/checkpoints/best.pt --n 64 --cls 0 --cfg_scale 2.0 \
                 --out eval/graphes/normal_samples.png --gif
```

- `--cls 0` = NORMAL, `--cls 1` = PNEUMONIA
- `--cfg_scale` : 0.0 = pas de guidance, 1.5-3.0 typique
- `--use_ddpm` : echantillonnage DDPM complet (1000 pas, ~10 min)
- sans : DDIM 50 pas (~1 min)

## Resultats attendus

Apres ~50-100 epochs sur le train split (5216 images) avec un GPU CUDA :
- FID < 50 (avec ~1000 samples synthetiques vs ~600 reels)
- Anatomie pulmonaire reconnaissable
- Distinction visible NORMAL vs PNEUMONIA (opacities visibles dans les samples PNEUMONIA)

## Reproductibilite

- `seed` fixe dans `config.yaml` (defaut 42).
- Versions des libs dans `requirements.txt`.
- Tous les hyperparams dans le checkpoint (`ckpt["config"]`).