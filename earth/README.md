# 🌍 Earth experiments (Tab. 2)

Conda env: see `../environment.yml`.
Datasets are loaded from `data_dir` (set in `configs/config.yaml`).

## 📁 Layout

```
configs/
  config.yaml         training/eval defaults (data_dir, batch_size, device, ...)
  winners.yaml        per-cell best hyperparameters from our sweeps (committed)
sweep.yml             wandb sweep template
src/
  main.py             single-run training entry point (also defines the 10 paper formulations)
  train.py            training loop
  eval.py             5-seed final evaluation
models/  task/        model code and dataset loader
```

## 🎯 Reproduce a paper cell (5-seed eval from `winners.yaml`)

```bash
cd earth
python -m src.eval \
  --formulation sphere-laplace-gradient \
  --dataset volcano \
  --seeds 0 1 2 3 4 \
  --save_json results/sphere-laplace-gradient_volcano.json
```

`--formulation` is one of the 8 keys defined in `src/main.py`:

```
euclidean-laplace             euclidean-gaussian-gradient
euclidean-laplace-gradient    sphere-laplace
sphere-gaussian-gradient      sphere-laplace-gradient
sphere-matern-nu2p5           sphere-matern-nuinf
```

`--dataset` is one of `earthquake | volcano | fire | flood`.

Any explicit CLI flag (`--lr`, `--temperature`, `--max_step`, …) overrides the
value pulled from `configs/winners.yaml`.

## 🔭 Run your own sweep

`sweep.yml` is the template. Fill in the `value: ...` placeholders at the top
(`project`, `name`, `dataset`, `type`, `kernel_type`, `use_grad_form`,
`matern_nu`), then:

```bash
cd earth
wandb sweep sweep.yml          # prints SWEEP_ID
wandb agent ENTITY/PROJECT/SWEEP_ID
```

The Bayesian search space (`n_blocks`, `hidden_dim`, `lr`, `temperature`,
`max_step`) matches paper Sec. F. For spectral cells (`matern_spectral`),
replace `temperature` with `matern_kappa` (range `[0.1, 10]`, log-uniform).

Once you have your own winners, drop them into a YAML mirroring
`configs/winners.yaml` and pass it to the eval CLI:

```bash
python -m src.eval --winners path/to/your_winners.yaml \
  --formulation sphere-laplace-gradient --dataset volcano --seeds 0 1 2 3 4
```
