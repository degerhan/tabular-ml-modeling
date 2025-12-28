# Numerai Modeling Task

## Mission

Build an ensemble achieving extraordinary Numerai performance. Targets (CV average):

- **numerai_corr ≥ 0.055**
- **correlation_contribution ≥ 0.035**

Payout = `0.75 * numerai_corr + 2.25 * correlation_contribution`

## Skill

Use the `tabular-ml-modeling` skill. Contains the Kaggle Grandmaster playbook.

## Compute

- GPU: A100-80GB (80GB VRAM)
- CPU: 12 cores, 160GB RAM
- Disk: 200GB

GPU availability:

- XGBoost: `device="cuda"` → go deep (30K trees)
- CatBoost: `task_type="GPU"` → go deep (30K trees)
- LightGBM: CPU only → keep light (2K trees)

## Data

- `dataset.parquet`: 4.5M rows, 2748 int8 features, era column, 6 targets (main: target_ender_20)
- `benchmark.parquet`: v52_lgbm_ender20 for correlation_contribution

## Critical Rules

1. **Validation**: Use time-ordered CV with embargo (4 eras gap for _20 targets and 12 eras gap for_60 targets). Train must come before val temporally. See `make_embargo_splits()` in skill.
2. **Features**: Keep as int8, never convert to float32
3. **Era**: Never use as model feature, only for CV splits
4. **Scoring**: Use groupby("era").apply() — predictions must be DataFrame:

```python
from numerai_tools.scoring import numerai_corr, correlation_contribution

# API: numerai_corr(predictions: DataFrame, targets: Series)
pred_col = "prediction"
per_era_nc = df.groupby("era").apply(
    lambda d: numerai_corr(d[[pred_col]], d["target_ender_20"])
)
per_era_cc = df.groupby("era").apply(
    lambda d: correlation_contribution(d[[pred_col]], d["v52_lgbm_ender20"], d["target_ender_20"])
)
nc = per_era_nc[pred_col].mean()
cc = per_era_cc[pred_col].mean()
payout = 0.75 * nc + 2.25 * cc
```

## Training Approach

Start light, let early stopping guide you deeper:

- Begin: `n_estimators=2000, learning_rate=0.01`
- Target: `n_estimators=30000, learning_rate=0.001`

## Execution

1. Read skill, load data, EDA
2. Train diverse baselines
3. Deep models: 3 frameworks × 6 targets
4. Feature engineering
5. Hill climbing ensemble on OOF
6. Stacking
7. Seed averaging
8. Retrain on 100% data

## Persistence

Platform is ephemeral. Save models, OOF predictions, and log progress to `numerai.log` frequently.

## If Plateauing

More diversity (TabNet, different hyperparameters), aggressive feature engineering, deeper GPU models, different ensemble weights.

Keep iterating until extraordinary.
