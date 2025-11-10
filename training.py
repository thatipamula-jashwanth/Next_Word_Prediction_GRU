import pandas as pd
import numpy as np
import json
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.layers import Embedding, Dense, GRU, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam


with open('tokenizer.json', 'r') as f:
    tokenizer_data = f.read()
tokenizer = tokenizer_from_json(tokenizer_data)

vocab_size = len(tokenizer.word_index) + 1
print("Vocab size:", vocab_size)

x_train = np.load('x_train.npy')
x_test = np.load('x_test.npy')
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')

max_len = x_train.shape[1]
print("Max sequence length:", max_len)


model = Sequential([
    Embedding(
        input_dim=vocab_size,
        output_dim=64,
        input_length=max_len,
        mask_zero=True 
    ),
    GRU(
        128,
        activation='tanh',
        recurrent_activation='sigmoid',
        dropout=0.1,             
        recurrent_dropout=0.1,
        return_sequences=False
    ),
  
    Dropout(0.2),
    Dense(vocab_size, activation='softmax') 
])


optimizer = Adam(learning_rate=0.0005)

model.compile(
    loss='categorical_crossentropy',
    optimizer=optimizer,
    metrics=['accuracy']
)

model.summary()

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=4,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    min_lr=1e-5
)

history = model.fit(
    x_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(x_test, y_test),
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

model.save('gru_text_gen_model.keras')
print("Model saved as gru_text_gen_model.keras")


