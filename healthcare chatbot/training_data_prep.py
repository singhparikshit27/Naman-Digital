import nltk
from nltk.stem import WordNetLemmatizer
import json
import pickle

#  NLTK Data Downloads 
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:  
    print("Downloading 'punkt' package for NLTK...")
    nltk.download('punkt')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:  
    print("Downloading 'wordnet' package for NLTK...")
    nltk.download('wordnet')

# Initialization 
lemmatizer = WordNetLemmatizer()
words = []
classes = []
documents = []
ignore_letters = ['!', '?', ',', '.']
data_file = open('intents.json').read()
intents = json.loads(data_file)

print("- Processing intents from intents.json ")

# Loop through each intent and its patterns 
for intent in intents['intents']:
    for pattern in intent['patterns']:
        word_list = nltk.word_tokenize(pattern)
        words.extend(word_list)
        documents.append((word_list, intent['tag']))
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

# Lemmatize, lowercase each word, and remove duplicates 
words = [lemmatizer.lemmatize(w.lower()) for w in words if w not in ignore_letters]
words = sorted(list(set(words)))
classes = sorted(list(set(classes)))

#  Verification Step 
print(f" {len(documents)} documents (patterns) processed.")
print(f" {len(classes)} classes (intents) found: {classes}")
print(f" {len(words)} unique lemmatized words in vocabulary.")

#  Save our processed data 
pickle.dump(words, open('words.pkl', 'wb'))
pickle.dump(classes, open('classes.pkl', 'wb'))

print("\n Data preparation complete. `words.pkl` and `classes.pkl` have been created. ")