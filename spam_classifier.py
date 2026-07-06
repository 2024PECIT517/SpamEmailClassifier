
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

data = pd.read_csv("spam.csv")


vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data["message"])


y = data["label"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = MultinomialNB()
model.fit(X_train, y_train)


predictions = model.predict(X_test)


accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", round(accuracy * 100, 2), "%")


email1 = ["Congratulations! You have won a free laptop."]
email2 = ["Please attend the meeting at 2 PM."]

email1_vector = vectorizer.transform(email1)
email2_vector = vectorizer.transform(email2)

print("\nEmail 1:", email1[0])
print("Prediction:", model.predict(email1_vector)[0])

print("\nEmail 2:", email2[0])
print("Prediction:", model.predict(email2_vector)[0])