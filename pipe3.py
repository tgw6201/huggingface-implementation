from transformers import pipeline

# Classifer pipeline
classifier = pipeline("zero-shot-classification")


# Classifier includes a message and then the respective tags
res = classifier(
    "This is a course about Python list comprehension",
    candidate_labels=["education","politics","business"],
)

# 
print(res)