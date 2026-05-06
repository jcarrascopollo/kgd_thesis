# 🧬 DNA promoter experiments

Conda env: see `../environment.yml`.
Promoter dataset is loaded from `data_dir` (set in `configs/config.yaml`).

## 📁 Layout

```
configs/
  config.yaml         training defaults (data_dir, batch_size, model, train, ...)
  winners.yaml        per-formulation hyperparameters from our sweeps (committed)
sweep.yaml            wandb sweep template
src/
  main.py             single-run training entry point (used by the sweep agent)
  train.py            training loop
models/  task/        model code and dataset loader
```

## 🎯 Reproduce a paper recipe

```bash
cd dna
python -m src.main --formulation sphere-laplace-gradient
```

`--formulation` loads `eta`, `sigma`, `max_step`, `lr`, plus the static
formulation fields (`model_type`, `kernel_type`, `use_grad_form`) from
`configs/winners.yaml`. Available keys: `sphere-laplace`,
`sphere-gaussian-gradient`, `sphere-laplace-gradient`. Any explicit CLI flag
overrides the value pulled from the YAML.

## ⚡ Run a single training job

Edit `configs/config.yaml` to pick the formulation (`type`, `kernel_type`,
`use_grad_form`, `kernel_norm`) and hyperparameters, then:

```bash
cd dna
python -m src.main
```

Any field in the config can be overridden on the CLI, e.g.

```bash
python -m src.main --model_type sphere --kernel_type laplace \
  --use_grad_form true --kernel_norm softmax \
  --sigma 0.05 --eta 0.1 --max_step 0.5 --lr 1e-5 \
  --temperatures "0.02, 0.05, 0.2"
```

## 🔭 Run a wandb sweep

`sweep.yaml` is the template. Fill in the placeholders (`name`, the formulation
parameters, and the `values` lists for the tuned axes), then:

```bash
cd dna
wandb sweep sweep.yaml          # prints SWEEP_ID
wandb agent ENTITY/PROJECT/SWEEP_ID
```
