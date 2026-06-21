import pickle

with open("models/model.pkl", "rb") as file:
    model = pickle.load(file)

with open("models/vectorizer.pkl", "rb") as file:
    vectorizer = pickle.load(file)

email = input("Enter Email Content: ")

email_vector = vectorizer.transform([email])

prediction = model.predict(email_vector)

print("\nPrediction:", prediction[0])