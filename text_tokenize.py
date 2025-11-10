import pandas as pd
import json
from tensorflow.keras.preprocessing.text import Tokenizer


df = pd.read_csv('cleaned_text.csv')
texts = df['text']

tokenizer = Tokenizer(lower = True, oov_token = "<OOV>")

tokenizer.fit_on_texts(texts)

with open('tokenizer.json','w') as f:
    f.write(tokenizer.to_json())

vocab_size = len(tokenizer.word_index) + 1
print('vocab_size',vocab_size)

sequences = tokenizer.texts_to_sequences(texts)
print('examples sequences',sequences[0])

pd.DataFrame(sequences).to_csv('sequences.csv',index=False)
