import pandas as pd 
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np 

df = pd.read_csv('sequences.csv')
sequences = df.apply(lambda row: [x for x in row.dropna().astype(float).tolist()], axis=1).tolist()

max_len = max(len(s) for s in sequences)

padded = pad_sequences(sequences, maxlen = max_len, padding = 'pre', dtype = 'float32')

padded_df = pd.DataFrame(padded)
padded_df.to_csv('padded_sequences.csv', index=False)

print('examples',padded[0])