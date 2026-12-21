# CNN Project – Demonstration Commands

## 1. Check dependencies
```powershell
.\.venv\Scripts\python.exe -c "import torch, torchvision, matplotlib, numpy; print('All dependencies installed successfully!')"
```

## 2. Run automatic predictions
```powershell
.\.venv\Scripts\python.exe -m src.predict
```

## 3. Predict my own character image
```powershell
.\.venv\Scripts\python.exe -m src.predict --image 1.png
```

## 4. Train the models (only if necessary)
```powershell
.\.venv\Scripts\python.exe -m src.train
```
## Run a file 
python src/evaluate.py

## Get the perameters
python -c "from src.model_baseline import BaselineCNN; model = BaselineCNN(); print('BaselineCNN trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))"

python -c "from src.model_modified import ModifiedCNN; model = ModifiedCNN(); print('ModifiedCNN trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))"