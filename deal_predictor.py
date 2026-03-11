from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

model = SentenceTransformer("all-MiniLM-L6-v2")

training_calls = [
    "We need this implemented next quarter",
    "We're just exploring options right now",
]

labels = [1, 0]  # closed vs lost

X = model.encode(training_calls)

clf = LogisticRegression()
clf.fit(X, labels)

def predict_deal(transcript):

    embedding = model.encode([transcript])

    probability = clf.predict_proba(embedding)[0][1]

    return probability