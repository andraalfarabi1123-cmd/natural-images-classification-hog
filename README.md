A. Natural Images Multiclass Classification using HOG & Classical ML
An end-to-end Computer Vision and Classical Machine Learning pipeline to classify natural images into 8 distinct categories using Histogram of Oriented Gradients (HOG) feature descriptors.

B. Project Overview
This project implements a robust classical machine learning workflow on the **Natural Images Dataset** (Kaggle), categorizing images across 8 classes: `airplane`, `car`, `cat`, `dog`, `flower`, `fruit`, `motorbike`, and `person`.

C. Key Highlights:
- Data Integrity & Exploratory Analysis: Eliminated duplicate images via MD5 hashing and conducted quality audits across spatial resolutions, luminance distribution, and Laplacian variance blur scores.
- Leakage-Free Augmentation: Applied stratified 80:20 train-test split prior to data augmentation (horizontal flips, rotation, and brightness adjustments) exclusively on the training set, scaling it 4x to 22,068 samples.
- HOG Feature Engineering: Extracted 1,764-dimensional feature descriptors per 128x128 image using skimage.feature.hog (orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2)).
- Model Benchmarking & Evaluation: Scaled features using StandardScaler and benchmarked three classical classifiers: K-Nearest Neighbors (KNN), Random Forest, and Support Vector Machine (SVM with RBF kernel).

D. Dataset & Preprocessing
- Dataset Source: https://www.kaggle.com/datasets/prasunroy/natural-images
- Total Valid Images: 6,897 images (2 corrupt/duplicate images removed)
- Target Classes (8): airplane, car, cat, dog, flower, fruit, motorbike, person
- Data Splitting: a. Train Set (80%): 5,517 images $\rightarrow$ Expanded to 22,068 samples via on-the-fly augmentation
                  b. Test Set (20%): 1,380 images (Untouched for unbiased testing

E. Feature Extraction Pipeline
- Grayscale Conversion & Resizing: Standardized image inputs to 128x28 resolution.
- HOG Descriptors: a. orientations = 9
                   b. pixels_per_cell = (16, 16)
                   c. cells_per_block = (2, 2)
                   d. Feature Vector Length: 1,764 dimensions per image
- Feature Scaling: Normalized via StandardScaler fitted strictly on augmented training vectors.

F. Model Benchmarking & Performance
| Model | Hyperparameters | Test Accuracy | Macro Avg F1 | Weighted Avg F1 |
| :--- | :--- | :---: | :---: | :---: |
| **K-Nearest Neighbors (KNN)** | `n_neighbors=5, metric='euclidean'` | 68.26% | 0.68 | 0.69 |
| **Random Forest** | `n_estimators=100, random_state=42` | 83.77% | 0.82 | 0.83 |
| **SVM (Best Classifier)** | `kernel='rbf', C=10.0, gamma='scale'` | **86.01%** | **0.85** | **0.86** |

---

Getting Started
1. Clone the repository
```bash
git clone [https://github.com/andraalfarabi1123-cmd/natural-images-classification-hog.git](https://github.com/andraalfarabi1123-cmd/natural-images-classification-hog.git)
cd natural-images-classification-hog
```
2. Install dependencies
```bash
pip install -r requirements_naturalimages.txt
```
3. Run the code
Launch Jupyter Notebook or Google Colab:
```bash
jupyter notebook SourceCode_ImageClassification_NaturalImages.ipynb
```

Author:
- Name: Muhammad Andra Alfarabi
- LinkedIn: linkedin.com/in/mandraa

