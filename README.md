# EMDUL

## Dependency Installation

```bash
conda create -n emdul python=3.12
conda activate emdul
conda install lightning==2.5.5 -c conda-forge
pip install -r requirements.txt
(cd model/P4Transformer && python setup.py install)
```

## Data Preprocessing

```bash
python tools/preprocess_dataset.py --dataset mmfi --root_dir /path/to/MM-Fi --out_dir data --seed 0
python tools/preprocess_dataset.py --dataset mmbody --root_dir /path/to/mmBody --out_dir data --seed 35
python tools/preprocess_dataset.py --dataset hmpear --root_dir /path/to/label --out_dir data
python tools/preprocess_dataset.py --dataset lidarhuman26m --root_dir /path/to/LiDARHuman26M --out_dir data --smpl-model /path/to/SMPL_NEUTRAL.pkl
```

## Training

```bash
python main.py -g 2 -n 1 -w 8 -b 64 -e 64 -c cfg/emdul/mmfi_hmpear.yml --exp_name mmfi_hmpear --version "$(date +%Y%m%d_%H%M%S)"
```

## Testing

[Download checkpoints (OneDrive, not fully reproducible)](https://1drv.ms/f/c/7909e7e979918707/IgDtG_5Eb0SOSYTemxhE248OAYfn1hx-dw_A6wmSHsU6EbI?e=m8qUzU)

```bash
python main.py -g 2 -n 1 -w 8 -b 64 -e 64 -c cfg/emdul/mmfi_hmpear.yml --exp_name mmfi_hmpear --checkpoint_path /path/to/student.ckpt --test
```
