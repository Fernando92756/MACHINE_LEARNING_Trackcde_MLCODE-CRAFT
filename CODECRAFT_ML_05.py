import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# Assumindo que um arquivo externo 'calorias.csv' contenha calorias médias por categoria de alimento
# Exemplo minimalista:
calorias_dict = {
    # Nome das classes do dataset como chave e calorias médias por porção como valor
    "apple_pie": 237, "baby_back_ribs": 350, "baklava": 330, "beef_carpaccio": 210,
    "beef_tartare": 230, "beet_salad": 120, "beignets": 310, "bibimbap": 430,
    # ... Continue para todas as 101 classes da base real
}

# Parâmetros
img_width, img_height = 100, 100
batch_size = 32
epochs = 20
train_dir = "food-101/images/train"
val_dir = "food-101/images/val"

# Data augmentation e pré-processamento
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='categorical'
)

num_classes = train_generator.num_classes

# Criar o modelo CNN
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(img_width, img_height, 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])

# Callback para interromper treino cedo se não melhorar
early_stop = EarlyStopping(monitor='val_loss', patience=3)

# Treinando o modelo
history = model.fit(
    train_generator,
    epochs=epochs,
    validation_data=val_generator,
    callbacks=[early_stop]
)

model.save('food101_cnn_model.h5')

# Plotar gráficos de precisão e perda
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Treino')
plt.plot(history.history['val_accuracy'], label='Validação')
plt.title('Acurácia do treinamento')
plt.xlabel('Época')
plt.ylabel('Acurácia')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Treino')
plt.plot(history.history['val_loss'], label='Validação')
plt.title('Loss do treinamento')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.legend()
plt.show()

# Função para predizer e estimar calorias
def predict_and_estimate_calories(img_path):
    from tensorflow.keras.preprocessing import image
    img = image.load_img(img_path, target_size=(img_width, img_height))
    img_array = image.img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    pred = model.predict(img_array)
    class_index = np.argmax(pred)
    
    class_label = list(train_generator.class_indices.keys())[class_index]
    calories = calorias_dict.get(class_label, 'Caloria desconhecida')
    
    print(f"Predição: {class_label}")
    print(f"Estimativa de calorias: {calories}")

# Uso de exemplo para uma imagem da pasta test:
# predict_and_estimate_calories("food-101/images/test/some_food_image.jpg")
