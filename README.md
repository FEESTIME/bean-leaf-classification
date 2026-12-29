# Bean Leaf Classification

Three-class image classifier for angular leaf spot, bean rust and healthy leaves.

## Results
- Training: 1,034 images
- Validation: 133 images
- Test: 128 images
- Best validation accuracy: 87.2%
- Test accuracy: 80.5%
- Test macro F1: 0.796

## Files
- Analysis.ipynb — analysis and prediction walkthrough
- train.py — CNN training and evaluation
- results/leaf_cnn.pt — trained checkpoint
- results/ — metrics, training history and charts
- REPORT.md — project summary

## Run
Install dependencies with `python -m pip install -r requirements.txt`. Open Analysis.ipynb from this folder in Jupyter. To retrain, extract the supplied dataset and run `python train.py --data PATH_TO_Data --epochs 20`. The data directory must contain train, validation and test folders, each with the three class subfolders. CPU training may take several minutes.

Raw images are not bundled. Use the provided dataset locally. Only load model files from trusted sources.
