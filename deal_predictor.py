from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

model = SentenceTransformer("all-MiniLM-L6-v2")

training_calls = [
    "We need this implemented next quarter",
    "We're just exploring options right now",
    "We need this implemented next quarter",  # closed
    "We're just exploring options right now", # lost
    "Sounds good, let's move forward",        # closed
    "Not interested at this time",            # lost
    "Can you send me a proposal?",            # maybe/closed
    "We need to check with the finance team", # maybe/lost
]

labels = [1, 0, 1, 0, 1, 0, 1, 1]  # now 8 labels matching 8 calls

X = model.encode(training_calls)

clf = LogisticRegression()
clf.fit(X, labels)

def predict_deal(transcript):

    embedding = model.encode([transcript])

    probability = clf.predict_proba(embedding)[0][1]

    return probability