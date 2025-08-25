import pandas as pd

print("Step 1: Loading and Preparing Data ")

# Loading dataset
try:
    df_fake = pd.read_csv('data/Fake.csv')
    df_true = pd.read_csv('data/True.csv')
    print("✅ Data loaded successfully!")
except FileNotFoundError:
    print("❌ Error: Make sure 'Fake.csv' and 'True.csv' are in a 'data' folder.")
    exit()

# Adding 'label' column- 1 for Fake, 0 for Real
df_fake['label'] = 1
df_true['label'] = 0

# Combining two dataframes into one
df = pd.concat([df_fake, df_true], ignore_index=True)

# Shuffling the dataframe randomly to mix real and fake news
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

#  Verifiying
print("✅ Data combined and shuffled!")
print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nDataset Information:")
df.info()


print("\n--- Step 2: Cleaning and Preprocessing Text ---")

# Combining title and text into a single feature column
df['full_text'] = df['title'] + ' ' + df['text']
print("✅ 'full_text' column created.")

#libraries for text cleaning
import re
import nltk
from nltk.corpus import stopwords


try:
    stopwords.words('english')
except LookupError:
    print("Downloading 'stopwords' from NLTK...")
    nltk.download('stopwords')
    print("✅ Download complete.")

# function to clean the text
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove\ing punctuation, numbers, and special characters
    text = re.sub('[^a-z]', ' ', text)
    # Removing common "stopwords"
    tokens = text.split()
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Apply the cleaning function to our 'full_text' column
print("Cleaning text... (This might take a minute or two)")
df['cleaned_text'] = df['full_text'].apply(preprocess_text)
print(" Text cleaning complete.")


# Verification
print("\nData after cleaning (showing original vs. cleaned):")
print(df[['full_text', 'cleaned_text', 'label']].head())


print("\n--- Step 3: Splitting Data, Training, and Saving the Model ---")

# libraries for modeling and saving
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import os

# 1. Split data into training (80%) and testing (20%) sets
X = df['cleaned_text']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(" Data split into train and test sets.")

# 2. Create and train the TF-IDF Vectorizer converts our text into a matrix of numbers
vectorizer = TfidfVectorizer(max_features=5000) # We'll use the top 5000 words
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
print(" Text vectorized successfully.")

# 3. Training Logistic Regression model
model = LogisticRegression()
model.fit(X_train_vec, y_train)
print(" Model training complete.")

# 4. Model Evaluation
predictions = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, predictions)
print(f"📈 Model Accuracy: {accuracy * 100:.2f}%")

# 5. Save the trained model 
if not os.path.exists('models'):
    os.makedirs('models')

joblib.dump(model, 'models/model.pkl')
joblib.dump(vectorizer, 'models/vectorizer.pkl')
print(" Model and vectorizer saved to the 'models' folder.")

print("\n MODEL BUILDING SCRIPT COMPLETE! ")