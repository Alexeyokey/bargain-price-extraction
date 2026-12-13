"""Equal-weight v5 ensemble, with category thresholds from training folds."""
MODELS = ["lr", "cat", "expert", "large"]
WEIGHTS = [.25, .25, .25, .25]
EPOCHS = {"large": 2, "nn": 2, "marker": 4}
THRESHOLDS = {"Realty": .425, "Goods": .5, "Transport": .475, "Services": .35}
MARGIN = 0.
