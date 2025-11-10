import pandas as pd
import numpy as np
import json
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical 
from tensorflow.keras.preprocessing.sequence import pad_sequences

df = pd.read_csv('padded_sequences.csv')
sequences = df.values

x = []
y = []

for seq in sequences:
    for i in range(1, len(seq)):
        x.append(seq[:i])
        y.append(seq[i])


max_len = max(len(s) for s in sequences)

x = pad_sequences(x,maxlen = max_len, padding = 'pre')
y = np.array(y)

with open ('tokenizer.json','r') as f:
    tokenizer_data = f.read()
tokenizer = tokenizer_from_json(tokenizer_data)

vocab_size = len(tokenizer.word_index) + 1
y = to_categorical(y, num_classes = vocab_size)

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

np.save('x_train.npy', x_train)
np.save('x_test.npy', x_test)
np.save('y_train.npy', y_train)
np.save('y_test.npy', y_test)

