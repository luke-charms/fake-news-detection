"""
Fake News Detection - ML Course Final Project
Dataset: Kaggle Fake and Real News Dataset
Author: Lukas Hjortenfeldt
Date: October 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from keras import models
from keras import layers

# 1) DATA LOADING AND EXPLORATION
print("\n1) DATA LOADING AND EXPLORATION")
print("-" * 80)

# Load the datasets
fake_df = pd.read_csv('Fake.csv')
true_df = pd.read_csv('True.csv')

# Add labels:
true_df['label'] = 0  # 0 for true news
fake_df['label'] = 1  # 1 for fake news

# Combine both datasets
df = pd.concat([fake_df, true_df], axis=0, ignore_index=True)
print(f"""
True news dataset loaded: {len(true_df)} articles
Fake news dataset loaded: {len(fake_df)} articles)
Combined dataset: {len(df)} total articles""")

print(f"\nClass balance:")
print(f"  Real news (0): {round(len(true_df) / len(df),3)}%")
print(f"  Fake news (1): {round(len(fake_df) / len(df),3)}%")

print(f"\nDataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMaking sure there are no missing values:")
noNan = all(df.isnull().sum() == 0)
print(f"{noNan} is true!")
assert(noNan)


# 2) DATA PREPROCESSING
print("\n2) DATA PREPROCESSING")
print("-" * 80)

# Combine title and text of articles for more features
df['content'] = df['title'] + ' ' + df['text']

# Shuffle dataset to mix fake and real news
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Text cleaning function
def clean_text(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs and email addresses
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Clean text, remove stopwords and lemmatize
def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    
    # Clean text
    text = clean_text(text)

    # Split up every word individually
    words = text.split()
    
    # Remove stopwords 
    words = [word for word in words if word not in stop_words and len(word) > 2]

    # Apply lemmatisation
    words = [lemmatizer.lemmatize(word) for word in words]
    
    return ' '.join(words)

print("processing text...")
df['processed_content'] = df['content'].apply(preprocess_text)
print("complete!")

# Split data
X = df['processed_content']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")


# 3) FEATURE EXTRACTION
print("\n3) FEATURE EXTRACTION")
print("-" * 80)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 4) MODEL TRAINING AND EVALUATION
print("\n4) MODEL TRAINING AND EVALUATION")
print("-" * 80)

# Convert sparse matrices to dense for Keras
X_train_dense = X_train_tfidf.toarray()
X_test_dense = X_test_tfidf.toarray()

# Create validation set (10% of training data)
val_split = int(len(X_train_dense) * 0.1)
x_val = X_train_dense[:val_split]
partial_x_train = X_train_dense[val_split:]
y_val = y_train.values[:val_split]
partial_y_train = y_train.values[val_split:]

print(f"Training samples: {len(partial_x_train)}")
print(f"Validation samples: {len(x_val)}")

print("\nBuilding NN...")
nn_model = models.Sequential([
    layers.Dense(16, activation='relu', input_shape=(5000,)),
    layers.Dense(16, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

nn_model.compile(optimizer='rmsprop',
              loss='binary_crossentropy',
              metrics=['accuracy'])

print("Model architecture:")
nn_model.summary()

# Train the model
print("\nTraining neural network...")
history = nn_model.fit(partial_x_train,
                       partial_y_train,
                       epochs=20,
                       batch_size=512,
                       validation_data=(x_val, y_val),
                       verbose=1)


# Evaluate neural network
nn_loss, nn_accuracy = nn_model.evaluate(X_test_dense, y_test.values, verbose=0)
nn_predictions = (nn_model.predict(X_test_dense, verbose=0) > 0.5).astype(int).flatten()

nn_precision = precision_score(y_test, nn_predictions)
nn_recall = recall_score(y_test, nn_predictions)
nn_f1 = f1_score(y_test, nn_predictions)


print(f"\nNeural Network Results:")
print(f"  Accuracy:  {nn_accuracy}")
print(f"  Precision: {nn_precision}")
print(f"  Recall:    {nn_recall}")
print(f"  F1-Score:  {nn_f1}")

# Dictionary to store results
results = {}

# Add neural network to results for comparison
results['Neural Network'] = {
    'accuracy': nn_accuracy,
    'precision': nn_precision,
    'recall': nn_recall,
    'f1': nn_f1,
    'predictions': nn_predictions,
    'model': nn_model
}

# Train Logistic Regression Model
print(f"\nTraining Logistic Regression Model...")
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train_tfidf, y_train)
y_pred = log_model.predict(X_test_tfidf)
    
# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
    
# Store results in dictionary
results['Logistic Regression'] = {
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1': f1,
    'predictions': y_pred,
    'model': 'Logistic Regression'
}

print(f"Accuracy:  {accuracy}")
print(f"Precision: {precision}")
print(f"Recall:    {recall}")
print(f"F1-Score:  {f1}")

# Train Random Forest Model
print(f"\nTraining Random Forest Model...")
fore_model = RandomForestClassifier(n_estimators=100, n_jobs=-1)
fore_model.fit(X_train_tfidf, y_train)
y_pred = fore_model.predict(X_test_tfidf)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
    
# Store results in dictionary
results['Random Forest'] = {
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1': f1,
    'predictions': y_pred,
    'model': 'Random Forest'
}

print(f"Accuracy:  {accuracy}")
print(f"Precision: {precision}")
print(f"Recall:    {recall}")
print(f"F1-Score:  {f1}")


# 5) MODEL EVALUATION
print("\n5) MODEL EVALUATION")
print("-" * 80)

# Find best model based on F1-score
best_model_name = max(results, key=lambda key: results[key]['f1'])
print(f"\nBest Model: {best_model_name}")
print(f"F1-Score: {results[best_model_name]['f1']}")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, results[best_model_name]['predictions'],
                          target_names=['Real News (0)', 'Fake News (1)']))

# Confusion Matrix
cm = confusion_matrix(y_test, results[best_model_name]['predictions'])
print("\nConfusion Matrix:")
print(cm)


# 6) VISUALIZATION
print("\n6) VISUALIZATION")
print("-" * 80)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Model Comparison
metrics_df = pd.DataFrame(results).T
ax = axes[0, 0]
metrics_df[['accuracy', 'precision', 'recall', 'f1']].plot(kind='bar', ax=ax)
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xlabel('Model')
ax.set_ylabel('Score')
ax.legend(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([0, 1])

# 2. Confusion Matrix
ax = axes[0, 1]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
ax.set_title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')
ax.set_ylabel('True Label')
ax.set_xlabel('Predicted Label')

# 3. Training History - Loss
ax3 = axes[1, 0]
ax3.plot(history.history['loss'], label='Training Loss', linewidth=2)
ax3.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
ax3.set_title('Neural Network - Loss Over Epochs', fontsize=12, fontweight='bold')
ax3.set_xlabel('Epoch')
ax3.set_ylabel('Loss')
ax3.legend()
ax3.grid(alpha=0.3)

# 4. Training History - Accuracy
ax4 = axes[1, 1]
ax4.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
ax4.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
ax4.set_title('Neural Network - Accuracy Over Epochs', fontsize=12, fontweight='bold')
ax4.set_xlabel('Epoch')
ax4.set_ylabel('Accuracy')
ax4.legend()
ax4.grid(alpha=0.3)

plt.tight_layout()
plt.show()
