import os
import shutil
import random

print("Starting dataset preparation...")

#  Configuration 
SOURCE_DIR = 'raw-img'
DEST_DIR = 'data/Animals-10'
TRAIN_SPLIT = 0.8 # 80% for training, 20% for validation

# Dictionary to map Italian folder names to English
CLASS_MAPPING = {
    'cane': 'dog',
    'gatto': 'cat',
    'cavallo': 'horse',
    'ragno': 'spider',
    'farfalla': 'butterfly',
    'gallina': 'chicken',
    'pecora': 'sheep',
    'mucca': 'cow',
    'scoiattolo': 'squirrel',
    'elefante': 'elephant'
}

# Script Logic 
if not os.path.exists(SOURCE_DIR):
    print(f"Error: Source directory '{SOURCE_DIR}' not found. Please make sure your 'raw-img' folder is in the same directory as this script.")
else:
    # Create base destination directories
    train_path = os.path.join(DEST_DIR, 'train')
    validation_path = os.path.join(DEST_DIR, 'validation')
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(validation_path, exist_ok=True)

    # Process each class
    for italian_name, english_name in CLASS_MAPPING.items():
        print(f"Processing class: {english_name}...")
        
        # Create class-specific subdirectories
        os.makedirs(os.path.join(train_path, english_name), exist_ok=True)
        os.makedirs(os.path.join(validation_path, english_name), exist_ok=True)
        
        # Get list of all images for the class
        class_source_dir = os.path.join(SOURCE_DIR, italian_name)
        images = [f for f in os.listdir(class_source_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        # Shuffle the images randomly
        random.shuffle(images)
        
        # Calculate the split index
        split_index = int(len(images) * TRAIN_SPLIT)
        
        # Split the list into train and validation sets
        train_images = images[:split_index]
        validation_images = images[split_index:]
        
        # Copy files to their new homes
        for img in train_images:
            shutil.copy(os.path.join(class_source_dir, img), os.path.join(train_path, english_name, img))
            
        for img in validation_images:
            shutil.copy(os.path.join(class_source_dir, img), os.path.join(validation_path, english_name, img))
            
    print("\nDataset preparation complete!")
    print(f"Your ready-to-use dataset is now in the '{DEST_DIR}' folder.")