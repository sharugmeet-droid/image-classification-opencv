import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from tensorflow.keras.datasets import cifar10
import seaborn as sns

# Load CIFAR-10 dataset
(X_train, y_train), (X_test, y_test) = cifar10.load_data()

# Convert to grayscale
def preprocess_images(images):
    processed = []
    for img in images:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (32, 32))
        normalized = resized / 255.0
        processed.append(normalized.flatten())
    return np.array(processed)

X_train_p = preprocess_images(X_train)
X_test_p = preprocess_images(X_test)

# Train-test split
X_train_p, X_val_p, y_train, y_val = train_test_split(
    X_train_p, y_train, test_size=0.2, random_state=42
)

# Train SVM model
svm = SVC(kernel='linear')
svm.fit(X_train_p, y_train.ravel())

# Predictions
y_pred = svm.predict(X_val_p)

# Accuracy
accuracy = accuracy_score(y_val, y_pred)
print("Model Accuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_val, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Image Enhancement Example
sample_img = X_test[0]
gray = cv2.cvtColor(sample_img, cv2.COLOR_BGR2GRAY)
enhanced = cv2.convertScaleAbs(gray, alpha=1.5, beta=30)
blur = cv2.GaussianBlur(enhanced, (5,5), 0)

# Display comparison
plt.figure(figsize=(10,4))
plt.subplot(1,3,1)
plt.title("Original")
plt.imshow(gray, cmap='gray')

plt.subplot(1,3,2)
plt.title("Enhanced")
plt.imshow(enhanced, cmap='gray')

plt.subplot(1,3,3)
plt.title("Blurred")
plt.imshow(blur, cmap='gray')
plt.show()

# Visualize predictions
class_names = ['airplane','car','bird','cat','deer','dog','frog','horse','ship','truck']

plt.figure(figsize=(10,5))
for i in range(5):
    plt.subplot(1,5,i+1)
    img = X_test[i]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flat = gray.flatten()/255.0
    pred = svm.predict([flat])[0]
    plt.imshow(gray, cmap='gray')
    plt.title(f"Pred: {class_names[pred]}")
    plt.axis('off')
plt.show()
