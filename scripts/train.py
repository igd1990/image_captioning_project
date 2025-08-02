# scripts/train.py
import tensorflow as tf 
from models.captioning_model import build_caption_model
from scripts.preprocess import preprocess_images, preprocess_captions
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Preprocess data
image_features = preprocess_images('data/train2014')
captions = preprocess_captions('data/annotations/captions_train2014.json')

# Tokenize captions
tokenizer = Tokenizer()
tokenizer.fit_on_texts(captions)
vocab_size = len(tokenizer.word_index) + 1  # Adding 1 for padding token

# Convert captions to sequences
sequences = tokenizer.texts_to_sequences(captions)
max_sequence_length = max([len(seq) for seq in sequences])
sequences = pad_sequences(sequences, maxlen=max_sequence_length)

# Create model
model = build_caption_model(vocab_size, max_sequence_length)

# Compile model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train model
model.fit([image_features, sequences], sequences, batch_size=32, epochs=10)

# Save the model
model.save('models/captioning_model.h5')
