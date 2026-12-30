# Iris Recognition with a Complex-Valued Neural Network

Identifies a person from a photo of their eye. Built as a group project for EE6555 (Computer Vision and its Applications) at IIT Kanpur.

![Training loss and validation accuracy over 50 epochs](docs/training_curves.png)

Iris texture is often described by both strength and phase. Ordinary networks work with real numbers only, so this project tests a network that uses complex numbers throughout and can represent both.

| | |
|---|---|
| **Input** | Near-infrared eye photos from CASIA-Iris-Thousand |
| **Output** | One of 200 identities (100 people, left and right eyes) |
| **Model** | 717,496-parameter complex-valued CNN, with a first layer that starts from Gabor filters |
| **Result** | 89.69% validation accuracy, likely optimistic (see [Results](#results)) |
| **Built with** | Python, PyTorch, complexPyTorch, OpenCV, scikit-learn |

## How it works

```mermaid
flowchart LR
    A["Eye photo"] --> B["Find the eye<br/>(Haar cascade)"]
    B --> C["Find the iris<br/>(Hough circles)"]
    C --> D["Crop to 64x64,<br/>boost contrast"]
    D --> E["Complex-valued<br/>CNN"]
    E --> F["Identity"]
```

1. **Find the iris:** a Haar cascade locates the eye, then a Hough transform finds the iris circle.
2. **Prepare the image:** the iris is cropped, resized and contrast-corrected. Flips, small rotations and brightness shifts turn 2,000 photos into 8,000.
3. **Classify:** four complex convolution layers feed a 200-way classifier. The training loss also encourages images of the same eye to line up in phase.

The code also unwraps each iris into a flat strip (Daugman normalisation), but the current model doesn't train on those strips.

## Results

| Test | Result |
|---|---:|
| Identification accuracy (200 identities, 1,600 images) | 89.69% |
| Verification equal error rate (are these two images the same eye?) | 36.99% |

**How to read these numbers:** the images were augmented before the random 80/20 split, so altered copies of the same photo can appear in both training and validation. The true accuracy on new photos is probably lower. The high verification error also shows that the model is much better at sorting known eyes than at comparing two images.

The next step is to split by original photo first, then retrain.

## Run it

You need the [CASIA-Iris-Thousand dataset](http://biometrics.idealtest.org/), which can't be shared here.

```bash
git clone https://github.com/kanak1506/EE6555-IrisDetection.git
cd EE6555-IrisDetection
pip install torch torchvision opencv-python numpy matplotlib seaborn scikit-learn jupyter complexPyTorch
jupyter notebook Verify_iris.ipynb
```

The notebook was written on Kaggle, so set `BASE_PATH` to your dataset folder first. The same steps are also available as scripts in `src/`, where you set `BASE_PATH` and `OUTPUT_BASE` in `train.py`.

## Limitations

- It only recognises the 200 eyes it was trained on. Adding someone new means retraining.
- The photos are clean and near-infrared, so ordinary webcam images would be much harder.

## Team

Anirudh Sairam, Anurag Thakur, Aravind Sarath Chandran, Kanak Potdar ([@kanak1506](https://github.com/kanak1506)) and Nikhil N.

**More detail:** [architecture, training settings and references](docs/project_details.md)

**License:** [MIT](LICENSE)
