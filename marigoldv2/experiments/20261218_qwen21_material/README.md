# Roughness + metallic on Qwen-Image 2.1 (Spellcast3D)

An add-on that turns a lit picture of an object into one picture of its material:
R = roughness, G = metallic, B = 0, linear in [0, 1]. It is trained like the albedo one
(`../20261105_qwen21_albedo`, whose README holds the recipe and what Qwen-Image 2.1
changed): a rank-128 LoRA on the 4-bit DiT of Qwen-Image-2.1-Turbo and a fine-tuned VAE
decoder, one transformer pass per picture. This experiment registers its modules and
adds only what is new.

## The recipe

The albedo run's: the picture's own latent as the target at t = 0.499, prediction =
input - velocity, masked L1 over the three channels (so B learns 0) + 0.2 x the DINOv3
spatial loss, batch 1, AdamW8bit, bf16; a learning rate of 5e-5 after a 200-step
warm-up, decaying linearly to a tenth at step 20,000, 30,000 steps. Validation and
visualisation every 2,000 steps, checkpoints every 5,000, `checkpoint-best` by
`material_mae`. The prompt is `qwen21_material` (`scripts/qwen21/make_prompt_embeds.py`
writes it beside the albedo one). The two trainer changes below apply to it.

## The two material sets, and the question every start asks

**Arb-Objaverse, the default** (`scripts/arb_objaverse/prepare_arb_objaverse.py`, dataset
config `20261218_arb_objaverse_material_512.yaml`): the albedo run's objects, 512-px
renders over black under seven lightings each. The script keeps only objects whose
Objaverse licence is CC-BY or CC0, and `credits.csv` next to the data lists each one's
author and page for attribution. Beside the lit pictures it keeps each view's `orm` map
(written through Blender's Raw view: value = code / 255; G = roughness, B = metallic).
The lit picture is shown as rendered or re-encoded as plain sRGB, as for the albedo.

**G-buffer TexVerse, chosen explicitly** (`scripts/texverse/prepare_texverse.py`, dataset
config `20261219_texverse_material_1024.yaml`): `YiboZhang2001/G-buffer-TexVerse` on
Hugging Face, models from Sketchfab rendered in Blender Cycles, larger and sharper: six
views per asset at 2048 or 4096 px, lit under three of 862 Poly Haven HDRIs, and for
about 44 % of the assets a `roughness_metallic` map. **Licences**: the dataset releases
its renders as CC0, but the models they show keep the licences they carry on the site
they came from, non-commercial and share-alike ones among them. The prepare script
applies no licence filter and records no licence: whoever trains on this set and
distributes the result answers for those licences.

Labels that say nothing about the surface are left out by object (trained on them, the
network answers a flat grey), by one rule both prepare scripts call (`labels.py`):
*default*: half or more of the surface at a value an exporter or a hosting site writes
when the author set none (roughness 0.6 / metallic 0, or 1 / 0, mostly); *constant*:
both maps one value all over, unless the object is metal. `material_stats.tsv` holds
every object's statistics, `material_left_out.txt` says who is left out and why. In a
sample of 280 Arb-Objaverse objects the rule left out 135 (88 default, 47 constant).

**The question.** Training goes through `scripts/qwen21/train_material.py`. Before
anything is loaded it explains both sets as above and asks

```
Train on G-buffer TexVerse instead of Arb-Objaverse? [y/N]
```

`y` trains on G-buffer TexVerse instead of Arb-Objaverse, not beside it (the two were
never trained mixed); `n` or Enter trains on Arb-Objaverse. `--dataset arb_objaverse` or
`--dataset texverse` answers in advance, and the script then says so in one line. With
nobody at a terminal to answer (input from a pipe or a file, `nohup`, a background job),
it stops and names that flag. Before the long model load it checks that the chosen
set's manifests exist, naming the prepare command that makes them; every other argument
goes to `train.py`. The set is the yaml's `material_dataset` (default `arb_objaverse`):
`train.py` itself takes it as a setting (`train.py --config ... material_dataset=texverse`)
and saves it with the run's config, so a resumed run keeps it.

## What is new

- `scripts/arb_objaverse/prepare_arb_objaverse.py`: the orm maps, one line of
  statistics per object (on every core), the material manifests (`<color png> <orm
  png>`); `--material_manifests` rewrites them from the statistics in seconds.
- `scripts/texverse/prepare_texverse.py`: bucket by bucket (`canonical/bsdf/<00..ff>.zip`,
  about 16.3 GB and 1,400 assets each), only what is needed is read by HTTP range
  requests (each asset's directory, its lit renders and map: about a quarter of a
  bucket). On every core, per asset and view: a square crop around the object (4 %
  margin, never under 1024 px), resized to a 1024-px master: the three lit pictures over
  black as JPEG (quality 95, 4:4:4) and one lossless PNG with R = roughness, G =
  metallic, B = coverage. Only kept objects are written; objects uploaded again and
  again with another picture on them (identical views, pixels and statistics) are kept
  once. A killed run continues where it stopped; `--manifests` rewrites the manifests.
- `data.py`: `ReadArbObjaverseMaterial` and `ReadTexVerseMaterial`: `material_gt` zero
  outside the object, the loss mask fully covered and lit (some views leave much of an
  object dark). The lit picture and the masks are read by the albedo experiment's
  functions. The run draws 512 / 768 / 1024 and flips at random.
- `validation.py`: `roughness_mae`, `roughness_psnr`, `metallic_mae`, `metallic_psnr` per
  picture; `material_mae`, the mean of the two MAEs, picks `checkpoint-best`. Beside each
  MAE stands its `..._flat_mae`: what the best single value for that picture would
  score, which a network with no detail cannot beat. The set also reports
  `metal_accuracy` beside `metal_share` (answering "never metal" is right
  1 - `metal_share` of the time), and the metallic error over the pixels whose label is
  above 0.5 (`metallic_mae_metal`) and the rest (`metallic_mae_nonmetal`),
  pixel-weighted.
- In `scripts/qwen21/`: `train_material.py` (the question above), `infer_material.py`,
  `average_checkpoints.py`. `train.py` takes `key=value` settings after its arguments;
  `scripts/download_assets.py --qwen21-material` fetches what this training needs.

## On a Linux pod (one 32 GB card with bf16, 64 GB of RAM or more, about 200 GB of disk)

```bash
git clone -b spellcast3d https://github.com/IgorAherne/marigold-v2 && cd marigold-v2
bash setup/setup_env.sh && conda activate marigold-v2   # or a venv: torch 2.10 cu128, then pip install -e .
hf auth login                                           # after accepting the DINOv3 terms on Hugging Face
python scripts/download_assets.py --qwen21-material     # Qwen-Image-2.1-Turbo (32.5 GB), DINOv3
python scripts/arb_objaverse/prepare_arb_objaverse.py   # 15 zips: ~150 GB down, ~104 GB kept (~6.3k objects)
python scripts/qwen21/make_prompt_embeds.py
python scripts/qwen21/train_material.py --output_dir output/train_runs --no_wandb   # asks which set
python scripts/qwen21/infer_material.py --image_dir <pictures> --output_dir output/material \
  --checkpoint output/train_runs/training_material_qwen21/checkpoint/checkpoint-5000
```

For G-buffer TexVerse, prepare it instead of (or beside) Arb-Objaverse and answer `y`:

```bash
python scripts/texverse/prepare_texverse.py             # 64 buckets: ~33k objects, ~245 GB read, ~60 GB kept
```

The TexVerse script measured, per asset with the map, 1.4 s (2048-px renders) and 4.4 s
(4096-px, 86 % of them) on one Ryzen 9 7950X core, ~4 s on average: ~2,400 core-seconds
and ~3.8 GB read per bucket, each kept object ~1.8 MB on disk. The 64 buckets take about
1.5 h on 32 such cores; a rented pod's virtual cores are often half as fast or slower,
so budget 3-4 h on 32 of them and 1-2 h on 64-128. Each worker peaks at about 0.7 GB of
RAM (`--workers` lowers the count); `--buckets 40` gives ~20k objects in two thirds of
the time. It stops when a range request fails six times in a row (a rerun continues
where it stopped). Should the server refuse that many requests, download buckets whole
(16 GB each) into a folder and pass it as `--bucket_dir`: the same code reads them from
disk.

A stopped run continues where it stopped, on the set it started with, without a
question:

```bash
python scripts/qwen21/train_material.py --no_wandb \
  --resume_run output/train_runs/training_material_qwen21/checkpoint/checkpoint-<N>
```

The albedo run's step times on Arb-Objaverse pictures (0.58 / 1.21 / 2.24 s at 512 /
768 / 1024 on an RTX 5090, compiled, without DINOv3) put the 30k steps at about
12-13 h. The validation is 200 pictures of 100 objects (Arb-Objaverse: one picture under
the first HDRI and one under the point lights per object, at 512 px; G-buffer TexVerse:
two side views under two HDRIs, at 1024 px), the visualisation 8 objects.

`infer_material.py` writes `<name>_roughness.png`, `<name>_metallic.png` (grey, linear,
the picture's alpha copied) and `<name>_sheet.png` per picture.

## Two trainer changes, and the learning rate

- **Half-precision weights are trained through float32 masters**
  (`marigoldv2/trainer/adamw8bit.py`). The LoRA and the decoder are held in bf16, and
  AdamW8bit wrote each update straight into them. bf16 keeps 8 significant bits: a
  weight of 0.02 moves only in steps of 2^-13 (about 1.2e-4), so an update under half of
  that is lost whole. Adam moves a weight by about the learning rate per step, so at
  5e-5 most updates to weights of 0.02 or more were lost, and at the schedule's floor of
  5e-6 most updates to weights of 0.002 or more; in a run trained that way, most of the
  decoder's weights did not change at all between two checkpoints 5,000 steps apart. The
  optimizer now updates a float32 copy of every half-precision parameter and gives the
  parameter the copy's rounded value; the network computes in bf16 as before. This
  changes the albedo experiment's training too.
- **The training decode's clamp lets correcting gradients through**
  (`_ClampInward` in `../20261105_qwen21_albedo/network_graph.py`). The decoder's output
  is clamped to [-1, 1]; a plain clamp gives a value pushed past a limit no gradient at
  all, however wrong it is, and a metallic map lives at its limits (0 and 1). The clamp
  now passes the gradient wherever it pulls a value back towards the range and cuts
  only what would push it further out. (With no clamp at all, a channel rightly past
  its limit, B with its constant 0, pays at every pixel; tried, it took a large share of
  the gradient.) The output is the same as before, bit for bit.
- **The learning rate.** The recipe's 5e-5 was used while updates were rounded away;
  with the float32 masters every update lands. Continuing a run from a checkpoint's
  weights with a fresh optimizer at 2e-5, the training loss and the validation both rose
  in the first thousand steps; at 1e-5 with a 500-step warm-up (the continue yaml) the
  validation improved over the following 20,000 steps. A first run from scratch with
  the masters has not been made: the first-run yaml keeps the recipe's 5e-5.

A continued run starts from a checkpoint's weights with a fresh optimizer, its own
learning rate and another seed (so that it draws other pictures):

```bash
mkdir -p assets/checkpoints/qwen21_material_start
cp output/train_runs/training_material_qwen21/checkpoint/checkpoint-20000/trainables.safetensors \
  assets/checkpoints/qwen21_material_start/
python scripts/qwen21/train_material.py --output_dir output/train_runs --no_wandb \
  --config marigoldv2/experiments/20261218_qwen21_material/training_material_qwen21_continue.yaml
```

## What to look at

- `evaluation/eval-<validation set>-iter002000.txt`:
  - `material_mae` beside `material_flat_mae`, what the best single value per picture
    would score: on a set of mostly uniform objects a low `material_mae` alone proves
    nothing. That value is picked with the label in hand, so it is a hard bar: a network
    can stay above it and still tell the materials apart (the next figures and the
    pictures say whether it does).
  - `metal_accuracy` against 1 - `metal_share`, and `metallic_mae_metal`: near the
    metal pixels' own mean value, the network has learnt "never metal". Glossy paint and
    dark surfaces read as metal are the known mistakes of such networks.
- `visualization/<visualisation set>/iter_002000/material_comparison/`: the predicted
  roughness should follow the texture of the label, not a flat grey; the error panels
  show where.
- From 5k on, `infer_material.py` on pictures of your own: single views, all the views
  of one object (their levels should agree) and a sheet of several objects (on one
  card: stop the run, infer, resume it as above).
- The validation of one checkpoint is noisy (200 pictures): judge a trend over several.

## Averaging checkpoints

In one run, the average of four late checkpoints validated better than every single
checkpoint the run had validated. `average_checkpoints.py` writes the mean of
checkpoints' trainables (each tensor averaged; a LoRA's A and B each on its own):

```bash
python scripts/qwen21/average_checkpoints.py --output_dir output/average \
  output/train_runs/<run>/checkpoint/checkpoint-20000 output/train_runs/<run>/checkpoint/checkpoint-25000 \
  output/train_runs/<run>/checkpoint/checkpoint-30000
```

Validate the average before using it, on the run's set: a run that starts from it and
validates at its first step, which comes before any update (it also writes
`checkpoint-best` and `checkpoint-latest`):

```bash
python scripts/qwen21/train_material.py --output_dir output/train_runs \
  --experiment_name average_check --no_wandb \
  paths.env_paths.checkpoint=output/average optimization.max_iter=1 "optimization.val_points=[1]"
```
