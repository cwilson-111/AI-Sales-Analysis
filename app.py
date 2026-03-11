from transcribe import transcribe_call
from analyze_call import analyze_call
from deal_predictor import predict_deal

file = "Sales Call Analysis\sales_call.mp3"

transcript = transcribe_call(file)

analysis = analyze_call(transcript)

probability = predict_deal(transcript)

print("TRANSCRIPT:")
print(transcript)

print("\nAI ANALYSIS:")
print(analysis)

print("\nDEAL PROBABILITY:")
print(probability)