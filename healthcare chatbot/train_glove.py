import json
import numpy as np
import pickle
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.preprocessing import LabelEncoder

print("Loading Data and GloVe Embeddings ")

# Load intents file
with open('intents.json') as file:
    data = json.load(file)

# Load GloVe embeddings
embedding_index = {}
with open('glove/glove.6B.100d.txt', encoding='utf-8') as f:
    for line in f:
        values = line.split()
        word = values[0]
        coefs = np.asarray(values[1:], dtype='float32')
        embedding_index[word] = coefs

print(f"✅ Found {len(embedding_index)} word vectors in GloVe.")

# Prepare Data for Training
training_sentences = []
training_labels = []
labels = []
for intent in data['intents']:
    for pattern in intent['patterns']:
        training_sentences.append(pattern)
        training_labels.append(intent['tag'])
    if intent['tag'] not in labels:
        labels.append(intent['tag'])

# Encode the labels
lbl_encoder = LabelEncoder()
lbl_encoder.fit(labels)
training_labels = lbl_encoder.transform(training_labels)

# Tokenize the sentences
vocab_size = 1000
oov_token = "<OOV>" # Out of Vocabulary token
tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
tokenizer.fit_on_texts(training_sentences)
word_index = tokenizer.word_index
sequences = tokenizer.texts_to_sequences(training_sentences)
padded_sequences = pad_sequences(sequences, truncating='post', maxlen=20)

# Create Embedding Matrix 
embedding_dim = 100
embedding_matrix = np.zeros((vocab_size, embedding_dim))
for word, i in word_index.items():
    if i < vocab_size:
        embedding_vector = embedding_index.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector

print("✅ Data prepared and embedding matrix created.")

#  Build the LSTM Model
model = Sequential()
model.add(Embedding(vocab_size, embedding_dim, weights=[embedding_matrix], input_length=20, trainable=False))
model.add(LSTM(128, return_sequences=True))
model.add(Dropout(0.5))
model.add(LSTM(64))
model.add(Dropout(0.5))
model.add(Dense(len(labels), activation='softmax'))

#  Compile and Train the Model 
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print("--- 🧠 Starting Model Training with GloVe... ---")
hist = model.fit(padded_sequences, np.array(training_labels), epochs=100, verbose=1)

# Save the New Model and Helper Files 
model.save('chatbot_glove_model.h5')
with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(lbl_encoder, f)

print("\n ✅ Training complete. `chatbot_glove_model.h5`, `tokenizer.pkl`, and `label_encoder.pkl` created. ")