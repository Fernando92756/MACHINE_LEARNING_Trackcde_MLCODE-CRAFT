import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
from skimage.feature import hog
import matplotlib.pyplot as plt

def load_images_and_labels(data_dir, limit_per_class=500):
    images = []
    labels = []
    cat_count, dog_count = 0, 0

    for filename in os.listdir(data_dir):
        if filename.startswith('cat') and cat_count < limit_per_class:
            label = 0  # Cat=0
        elif filename.startswith('dog') and dog_count < limit_per_class:
            label = 1  # Dog=1
        else:
            continue

        path = os.path.join(data_dir, filename)
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)  # carrega em escala de cinza
        if img is None:
            continue

        img = cv2.resize(img, (64, 64))  # Reduz tamanho para 64x64 pixels
        images.append(img)
        labels.append(label)

        if label == 0:
            cat_count += 1
        else:
            dog_count += 1

        if cat_count >= limit_per_class and dog_count >= limit_per_class:
            break

    return images, labels

def extract_features(images):
    feature_list = []
    for img in images:
        hog_features = hog(img, pixels_per_cell=(8,8), cells_per_block=(2,2), feature_vector=True)
        feature_list.append(hog_features)
    return np.array(feature_list)

# Caminho para as imagens treináveis
data_dir = "train"  # ajuste para o local correto onde descompactou as imagens

# Carregar imagens (limitar a 500 por classe para treino rápido)
images, labels = load_images_and_labels(data_dir, limit_per_class=500)

# Extrair features HOG (Histogram of Oriented Gradients)
features = extract_features(images)

# Dividir em treino e teste (80%-20%)
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# Criar e treinar SVM
svm_model = SVC(kernel='linear')
svm_model.fit(X_train, y_train)

# Fazer previsões
y_pred = svm_model.predict(X_test)

# Avaliar
print(f"Acurácia: {accuracy_score(y_test, y_pred)*100:.2f}%")
print("\nRelatório de classificação:\n", classification_report(y_test, y_pred, target_names=['Cat', 'Dog']))

# Visualizar alguns exemplos previstos
fig, axes = plt.subplots(2, 5, figsize=(12, 6))
axes = axes.flatten()

for i, idx in enumerate(range(10)):
    img = images[idx]
    true_label = 'Dog' if labels[idx] == 1 else 'Cat'
    pred_label = 'Dog' if svm_model.predict([features[idx]])[0] == 1 else 'Cat'

    axes[i].imshow(img, cmap='gray')
    axes[i].set_title(f"True: {true_label}\nPred: {pred_label}")
    axes[i].axis('off')
plt.tight_layout()
plt.show()
