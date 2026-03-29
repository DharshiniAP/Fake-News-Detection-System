import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("FakeNewsNet.csv")

# Split data
X = data['title']
y = data['real']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Convert text → numbers
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train model
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# Predict
y_pred = model.predict(X_test_vec)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Test with custom input
while True:
    news = input("\nEnter news text: ")
    news_vec = vectorizer.transform([news])
    prediction = model.predict(news_vec)

    if prediction[0] == 0:
        print("✅ Real News")
    else:
        print("❌ Fake News")