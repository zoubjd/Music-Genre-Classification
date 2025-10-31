import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.datasets import make_classification # ts creates a random n-class classification dataset (basically pulls a new set out of its ahh)
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import tensorflow as tf

music_data_3sec = pd.read_csv('gtzan-dataset-music-genre-classification\\versions\\1\\Data\\features_3_sec.csv')
print(music_data_3sec.columns)
features = music_data_3sec.drop(columns=['filename', 'label', 'length'])
print("Features:", features)

y = music_data_3sec['label']
X = features.values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

clf = DecisionTreeClassifier()
clf = clf.fit(X_train, y_train)

predictions = clf.predict(X_test)

score = accuracy_score(y_test, predictions)
print("Decision Tree Classifier Accuracy:", score)

rfc = RandomForestClassifier(n_estimators=200, random_state=42)
rfc.fit(X_train, y_train)
rfc_predictions = rfc.predict(X_test)
rfc_score = accuracy_score(y_test, rfc_predictions)
print("Random Forest Classifier Accuracy:", rfc_score)

music_data_30sec = pd.read_csv('gtzan-dataset-music-genre-classification\\versions\\1\\Data\\features_30_sec.csv')
features_30sec = music_data_30sec.drop(columns=['filename', 'label', 'length'])
y_30sec = music_data_30sec['label']
X_30sec = features_30sec.values

X_train_30sec, X_test_30sec, y_train_30sec, y_test_30sec = train_test_split(
    X_30sec, y_30sec, test_size=0.2, stratify=y_30sec, random_state=42
)

clf_30sec = DecisionTreeClassifier()
clf_30sec = clf_30sec.fit(X_train_30sec, y_train_30sec)

predictions = clf_30sec.predict(X_test_30sec)

score = accuracy_score(y_test_30sec, predictions)
print("Decision Tree Classifier 30sec Accuracy:", score)

rfc_30sec = RandomForestClassifier(n_estimators=500, random_state=42, max_depth=None)
rfc_30sec.fit(X_train_30sec, y_train_30sec)
rfc_30sec_predictions = rfc_30sec.predict(X_test_30sec)
rfc_30sec_score = accuracy_score(y_test_30sec, rfc_30sec_predictions)
print("Random Forest Classifier 30sec Accuracy:", rfc_30sec_score)

train_size = 0.7
val_size = 0.15
test_size = 0.15
dataset = tf.keras.utils.image_dataset_from_directory(
    'gtzan-dataset-music-genre-classification\\versions\\1\\Data\\images_original\\',
    image_size=(128, 128),
    batch_size=32,
    seed=42
)

# total number of batches
dataset_size = len(dataset)
train_ds = dataset.take(int(dataset_size * train_size))
val_ds = dataset.skip(int(dataset_size * train_size)).take(int(dataset_size * val_size))
test_ds = dataset.skip(int(dataset_size * (train_size + val_size)))



train_ds = train_ds.map(lambda x, y: (x / 255.0, y))
val_ds = val_ds.map(lambda x, y: (x / 255.0, y))
test_ds = test_ds.map(lambda x, y: (x / 255.0, y))

model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])


model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(train_ds, validation_data=val_ds, epochs=10)
test_loss, test_acc = model.evaluate(test_ds)
print("Test accuracy:", test_acc)

transfer_model = tf.keras.applications.MobileNetV2(
    input_shape=(128,128,3),
    alpha=1.0,
    include_top=False,
    weights="imagenet",
    input_tensor=None,
    pooling=None,
    classes=1000,
    classifier_activation="softmax",
    name=None,
)

transferred_model = tf.keras.Sequential([
    transfer_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

transferred_model.layers[0].trainable = False

transferred_model.compile(optimizer='adam',
                          loss='sparse_categorical_crossentropy',
                          metrics=['accuracy'])


transferred_model.fit(train_ds, validation_data=val_ds, epochs=10)
transfer_test_loss, transfer_test_acc = transferred_model.evaluate(test_ds)
print("Transfer model Test accuracy:", transfer_test_acc)

