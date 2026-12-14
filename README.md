# Climate Risk Classification

This project predicts whether a recorded death is climate-sensitive.

## Results

Cross-validation uses 5 folds, split by location. Most test rows come from locations that never appear in training (1,004 of 1,030), so splitting by location gives a fairer estimate than a random split.

Out-of-fold F1 is 0.8164 at a threshold of 0.37, AUC is 0.8192, and the final score is 0.8175.

The tree count and threshold were both picked from these same out-of-fold predictions, so the score is a little optimistic. At the default threshold of 0.5 the score is 0.7896.

## Files

- `config.py`: settings shared by training, experiments and the API.
- `data.py`: loads the data and joins the climate features on `ID`.
- `feature_engineering.py`: `fit_feature_state()` learns bin edges, quantile cut-offs and zone means from the training rows. `transform()` applies them to any frame.
- `model.py`: grouped cross-validation, tree and threshold selection, and final training with LightGBM.
- `main.py`: trains the model and writes `submission.csv` and the files in `artifacts/`.
- `predict.py`: `ClimateRiskModel` loads the saved model and scores records.
- `experiment.py`: compares feature sets with the same cross-validation.
- `test_parity.py`: checks that the saved artifacts give the same results as training.
- `app.py`: the FastAPI service with `/health`, `/predict` and `/predict/batch`.
- `Dockerfile`: builds the API image.

## Reproduce

```bash
pip install -r requirements.txt
mkdir -p data   # put Train.csv, Test.csv and climate_features.csv here
python main.py
python test_parity.py
```

The data folder is git-ignored. The model files in `artifacts/` are committed so the Docker image can be built.
