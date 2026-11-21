# Krishisamruddhi: Crop Disease Detection

A web app that detects crop diseases and pests from a leaf photo. Upload an image and get the predicted class with a confidence score.

**Live demo:** https://krishisamruddhi.onrender.com/ (if the first load is slow, the instance may be waking up)

Built by a team for the e-Yantra Innovation Challenge. I worked on the CNN model and its integration into the web app.

## What it does

- Upload a leaf image (JPG or PNG) and get the top-1 prediction with confidence.
- Covers **42 classes** across cotton, rice, wheat, maize and sugarcane. Classes include diseases (for example Rice Blast, Wheat Black Rust, Anthracnose on Cotton), pests (for example Cotton Aphid, Maize Fall Armyworm, Pink Bollworm) and healthy leaves.
- Two pages: `/` (home) and `/detect/` (upload and result).

## How it works

```
image upload -> Django view -> resize to 64x64 -> CNN (PyTorch, CPU) -> softmax -> top-1 class + confidence
```

| Part | Detail |
|---|---|
| Model | Small CNN: 2 conv blocks (32 and 64 filters) + 2 fully connected layers |
| Input | RGB, resized to 64x64 |
| Output | 42 classes |
| Accuracy | about 80% top-1 |
| Dataset | Kaggle: 20k Multi-Class Crop Disease Images |
| Backend | Django 5, PyTorch, TorchVision, Pillow |
| Static files | WhiteNoise |
| Hosting | Render |

The model is loaded once at startup (`disease_detection/predictor.py`) and runs on CPU.

## Run it locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r src/requirements.txt
python src/manage.py migrate
python src/manage.py runserver   # http://127.0.0.1:8000/
```

## Project structure

```
src/
  manage.py
  krishisamruddhi/            Django project settings
  disease_detection/
    views.py                  upload + prediction views
    predictor.py              model loading, preprocessing, CLASS_NAMES
    ml_model/model.py         CNN definition
    ml_model/model.pth        trained weights
    templates/                home.html, detect.html
  static/                     CSS and images
```

To replace the model, swap `model.pth` and keep the class order in `CLASS_NAMES` the same as in training.

## Limitations

- Small 64x64 input, so fine detail on leaves is lost.
- Trained on a public Kaggle dataset, so accuracy on real field photos may be lower than the reported figure.
- Handles one still image at a time; there is no video or batch support.
- The training code is not in this repo yet. Replace this line with the accuracy split (validation or test) and a link to the training notebook once added.

## License

Educational project. Check the Kaggle dataset's license before commercial use.
