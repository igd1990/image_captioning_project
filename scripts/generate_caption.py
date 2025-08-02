# scripts/generate_caption.py
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from models.captioning_model import build_caption_model

def generate_caption(image_features, model, tokenizer, max_sequence_length=20):
    """
    Generate a caption for an image.
    """
    # Preprocess image features and start sequence
    start_seq = tokenizer.texts_to_sequences(['startseq'])[0]
    start_seq = pad_sequences([start_seq], maxlen=max_sequence_length)

    # Generate the caption
    for _ in range(max_sequence_length):
        predicted_word = model.predict([image_features, start_seq])
        word_index = np.argmax(predicted_word[0])
        
        # Break if EOS token is predicted
        if word_index == tokenizer.word_index['endseq']:
            break
        
        # Add predicted word to the sequence
        start_seq = np.append(start_seq, [[word_index]], axis=1)

    caption = tokenizer.sequences_to_texts(start_seq)
    return caption

# Example usage
image_features = preprocess_images('data/train2014')[0]  # Example image
caption = generate_caption(image_features, model, tokenizer)
print(caption)
