import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

# Use MPS if available (for Apple Silicon), else CPU
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

model_name = "distilbert-base-uncased-finetuned-sst-2-english"
model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name)

classifier = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=0 if device.type == "mps" else -1)

X_train = [
    "I've been waiting for a HuggingFace course my whole life.",
    "Python is great!",
    "Chinese is difficult"
]

res = classifier(X_train)
print(res)

# Manual tokenization and model forward pass
batch = tokenizer(X_train, padding=True, truncation=True, max_length=512, return_tensors="pt")
batch = {k: v.to(device) for k, v in batch.items()}  # move to MPS or CPU

with torch.no_grad():
    outputs = model(**batch)
    print(outputs)
    predictions = F.softmax(outputs.logits, dim=1)
    print(predictions)
    labels = torch.argmax(predictions, dim=1)
    print(labels)
