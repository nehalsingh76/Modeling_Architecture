#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the "../input/" directory.
# For example, running this (by clicking run or pressing Shift+Enter) will list the files in the input directory

import os
import string
from string import digits
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
import re

import seaborn as sns
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from keras.layers import Input, LSTM, Embedding, Dense, Dropout
from keras.layers import CuDNNLSTM, TimeDistributed
from keras.models import Model


# In[2]:


lines=pd.read_csv(r"C:\Users\anami\Downloads\Hindi_English_Truncated_Corpus.csv (1).zip",encoding='utf-8')


# In[3]:


pd.isnull(lines).sum()


# In[4]:


lines=lines[~pd.isnull(lines['english_sentence'])]


# In[5]:


lines.drop_duplicates(inplace=True)
lines.shape


# In[6]:


lines=lines.sample(n=20000,random_state=42)
lines.shape


# In[7]:


# Lowercase all characters
lines['english_sentence']=lines['english_sentence'].apply(lambda x: x.lower())
lines['hindi_sentence']=lines['hindi_sentence'].apply(lambda x: x.lower())


# In[8]:


# Remove quotes
lines['english_sentence']=lines['english_sentence'].apply(lambda x: re.sub("'", '', x))
lines['hindi_sentence']=lines['hindi_sentence'].apply(lambda x: re.sub("'", '', x))


# In[9]:


exclude = set(string.punctuation) # Set of all special characters
# Remove all the special characters
lines['english_sentence']=lines['english_sentence'].apply(lambda x: ''.join(ch for ch in x if ch not in exclude))
lines['hindi_sentence']=lines['hindi_sentence'].apply(lambda x: ''.join(ch for ch in x if ch not in exclude))


# In[10]:


# Remove extra spaces
lines['english_sentence']=lines['english_sentence'].apply(lambda x: x.strip())
lines['hindi_sentence']=lines['hindi_sentence'].apply(lambda x: x.strip())


# In[11]:


# Add start and end tokens to target sequences
lines['hindi_sentence'] = lines['hindi_sentence'].apply(lambda x : 'sostok '+ x + ' eostok')
lines.head()


# In[12]:


# get hindi and english word counts in each sentence
lines['length_eng_sentence']=lines['english_sentence'].apply(lambda x:len(x.split(" ")))
lines['length_hin_sentence']=lines['hindi_sentence'].apply(lambda x:len(x.split(" ")))
lines.head()


# In[13]:


import matplotlib.pyplot as plt

lines[['length_eng_sentence', 'length_hin_sentence']].hist(bins = 20)
plt.show()


# In[14]:


lines[lines['length_eng_sentence']>20].shape


# In[15]:


lines[lines['length_eng_sentence']>2].shape


# In[16]:


lines[lines['length_hin_sentence']>20].shape


# In[17]:


max_length_src=20
max_length_tar=20


# In[18]:


# filter out lines with max words as above
lines=lines[lines['length_eng_sentence']<=max_length_src]
lines=lines[lines['length_hin_sentence']<=max_length_tar]
lines.shape


# In[19]:


lines.shape


# In[20]:


X, y = lines['english_sentence'], lines['hindi_sentence']
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, shuffle=True,
                                                    random_state=42)
X_train.shape, X_val.shape


# In[27]:


X_train


# In[21]:


# Lets tokenize the text to get the vocab count , you can use Spacy here also

from keras.preprocessing.text import Tokenizer 
from tensorflow.keras.preprocessing.sequence import pad_sequences

# prepare a tokenizer on training data
x_tokenizer = Tokenizer() 
x_tokenizer.fit_on_texts(list(X_train))


# In[30]:


len(X_train[0])


# In[34]:


len(X_train[1])


# In[ ]:





# In[ ]:





# In[52]:


len(x_tokenizer.word_index)


# In[24]:


x_tokenizer.word_counts


# In[25]:


x_tokenizer.document_count


# In[29]:


x_tokenizer[0]


# In[36]:


from tensorflow.keras.preprocessing.sequence import pad_sequences


# In[37]:


# minimum frequency for common word category
thresh=4

rare_word_cnt=0
tot_cnt=0
rare_word_freq=0
tot_freq=0

for key, value in x_tokenizer.word_counts.items():
    tot_cnt = tot_cnt+1
    tot_freq = tot_freq+value
    if(value<thresh):
        rare_word_cnt = rare_word_cnt+1
        rare_word_freq = rare_word_freq+value
    
print("% of rare words in vocabulary:",(rare_word_cnt/tot_cnt)*100)
print("Total Coverage of rare words:",(rare_word_freq/tot_freq)*100)


# In[38]:


# prepare a tokenizer as per above count on training data
x_tokenizer = Tokenizer(num_words = tot_cnt)#tot_cnt-rare_word_cnt) 
x_tokenizer.fit_on_texts(list(X_train))

# convert text sequences into integer sequences (i.e one-hot encodeing all the words)
x_tr_seq    =   x_tokenizer.texts_to_sequences(X_train) 
x_val_seq   =   x_tokenizer.texts_to_sequences(X_val)

# padding zero upto maximum length
x_tr    =   pad_sequences(x_tr_seq,  maxlen=max_length_src, padding='post')
x_val   =   pad_sequences(x_val_seq, maxlen=max_length_src, padding='post')

# size of vocabulary ( +1 for padding token as it is not present in tokenizer vocab)
x_voc   =  x_tokenizer.num_words + 1

print("Size of vocabulary in X = {}".format(x_voc))


# In[51]:


x_tr_seq


# In[41]:


x_tr.shape


# In[40]:


x_tr[0]


# In[47]:


model=Sequential()
model.add(SimpleRNN(32,input_shape=(20,1),return_sequences=False))
model.add(Dense(1,activation='sigmoid'))
model.summary()


# In[44]:


from keras import Sequential


# In[46]:


from keras.layers import Dense,SimpleRNN,Embedding,Flatten


# In[ ]:


model.compile(loss='binary_crossentropy',optimizer='adam',metrics=['accuracy'])
model.fit()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[48]:


# prepare a tokenizer on training data
y_tokenizer = Tokenizer() 
y_tokenizer.fit_on_texts(list(y_train))

# minimum frequency for common word category
thresh=4

rare_word_cnt=0
tot_cnt=0
rare_word_freq=0
tot_freq=0

for key, value in y_tokenizer.word_counts.items():
    tot_cnt = tot_cnt+1
    tot_freq = tot_freq+value
    if(value<thresh):
        rare_word_cnt = rare_word_cnt+1
        rare_word_freq = rare_word_freq+value
    
print("% of rare words in vocabulary:",(rare_word_cnt/tot_cnt)*100)
print("Total Coverage of rare words:",(rare_word_freq/tot_freq)*100)


# In[49]:


# prepare a tokenizer as per above count on training data
y_tokenizer = Tokenizer(num_words = tot_cnt)#tot_cnt-rare_word_cnt) 
y_tokenizer.fit_on_texts(list(y_train))

# convert text sequences into integer sequences (i.e one-hot encodeing all the words)
y_tr_seq    =   y_tokenizer.texts_to_sequences(y_train) 
y_val_seq   =   y_tokenizer.texts_to_sequences(y_val)

# padding zero upto maximum length
y_tr    =   pad_sequences(y_tr_seq,  maxlen=max_length_tar, padding='post')
y_val   =   pad_sequences(y_val_seq, maxlen=max_length_tar, padding='post')

# size of vocabulary ( +1 for padding token as it is not present in tokenizer vocab)
y_voc   =  y_tokenizer.num_words + 1

print("Size of vocabulary in X = {}".format(y_voc))


# In[50]:


# Encoder
embedding_dim = 300
latent_dim = 300

encoder_inputs = Input(shape=(max_length_src,))

# Embedding Layer
enc_emb =  Embedding(x_voc, embedding_dim)(encoder_inputs)

# LSTM layer
#encoder_lstm = CuDNNLSTM(latent_dim, return_state=True)
encoder_lstm = LSTM(latent_dim, return_state=True, recurrent_dropout=0.2)
encoder_outputs, state_h, state_c = encoder_lstm(enc_emb)

# We discard 'encoder_outputs' and only keep the states.
encoder_states = [state_h, state_c]


# In[29]:


decoder_inputs = Input(shape=(None,))

# Embedding layer
dec_emb_layer = Embedding(y_voc, embedding_dim)
dec_emb = dec_emb_layer(decoder_inputs)

# We set up our decoder to return full output sequences,
# and to return internal states as well. We don't use the
# return states in the training model, but we will use them in inference.
#decoder_lstm = CuDNNLSTM(latent_dim, return_sequences=True, return_state=True)
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, recurrent_dropout=0.2)
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)

# Dense layer
decoder_dense = TimeDistributed(Dense(y_voc, activation='softmax'))
decoder_outputs = decoder_dense(decoder_outputs)

# Define the model that will turn
# 'encoder_input_data' & 'decoder_input_data' into 'decoder_target_data'
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
model.compile(optimizer='rmsprop', loss='sparse_categorical_crossentropy')


# In[30]:


model.summary()


# In[31]:


train_samples = len(x_tr)
val_samples = len(x_val)
batch_size = 16
epochs = 15


# In[32]:


history = model.fit([x_tr, y_tr[:,:-1]], y_tr.reshape(y_tr.shape[0], y_tr.shape[1], 1)[:,1:], 
                  batch_size=batch_size,
                  #steps_per_epoch = train_samples//batch_size,
                  epochs=epochs,
                  validation_data = ([x_val,y_val[:,:-1]], y_val.reshape(y_val.shape[0],y_val.shape[1], 1)[:,1:]),
                  #validation_steps = val_samples//batch_size
                   )


# In[33]:


from matplotlib import pyplot
pyplot.plot(history.history['loss'], label='train')
pyplot.plot(history.history['val_loss'], label='test')
pyplot.legend()
pyplot.show()


# In[44]:


reverse_target_word_index = y_tokenizer.index_word
reverse_source_word_index = x_tokenizer.index_word
target_word_index = y_tokenizer.word_index


# In[45]:


# Encode the input sequence to get the feature vector
# encoder model input and out are taken directly from model defined earlier
encoder_model = Model(encoder_inputs, encoder_states)

# Decoder setup
# Below tensors will hold the states of the previous time step
decoder_state_input_h = Input(shape=(latent_dim,))
decoder_state_input_c = Input(shape=(latent_dim,))
decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]

# Get the embeddings of the decoder sequence
dec_emb2 = dec_emb_layer(decoder_inputs)

# To predict the next word in the sequence, 
# set the initial states to the states from the previous time step
decoder_outputs2, state_h2, state_c2 = decoder_lstm(dec_emb2, 
                                                    initial_state=decoder_states_inputs)
decoder_states2 = [state_h2, state_c2]

# A dense softmax layer to generate prob dist. over the target vocabulary
decoder_outputs2 = decoder_dense(decoder_outputs2) 
# Final decoder model
decoder_model = Model(
    [decoder_inputs] + decoder_states_inputs,
    [decoder_outputs2] + decoder_states2)


# In[46]:


decoder_model.summary()


# In[47]:


def decode_sequence(input_seq):
    # Encode the input as state vectors.
    e_h, e_c = encoder_model.predict(input_seq)
    
    # Generate empty target sequence of length 1.
    target_seq = np.zeros((1,1))
    
    # Populate the first character of target sequence with the start word.
    target_seq[0, 0] = target_word_index['sostok']

    # Sampling loop for a batch of sequences
    # (to simplify, here we assume a batch of size 1).
    stop_condition = False
    decoded_sentence = ''
    while not stop_condition:
        output_tokens, h, c = decoder_model.predict([target_seq] + [e_h, e_c])

        # Sample a token
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_token = reverse_target_word_index[sampled_token_index]
        if(sampled_token!='eostok'):
            decoded_sentence += ' '+sampled_token
            
        # Exit condition: either hit max length or find stop word.
        if (sampled_token == 'eostok' or len(decoded_sentence.split()) >= (max_length_tar-1)):
            stop_condition = True

        # Update the target sequence (of length 1).
        target_seq = np.zeros((1,1))
        target_seq[0, 0] = sampled_token_index

        # Update states
        e_h, e_c = [h, c]

    return decoded_sentence


# In[48]:


def eng2text(input_seq):
    newString=''
    for i in input_seq:
        if(i!=0):
            newString=newString+reverse_source_word_index[i]+' '
    return newString

def hindi2text(input_seq):
    newString=''
    for i in input_seq:
        if(i!=0):
            newString=newString+reverse_target_word_index[i]+' '
    return newString


# In[49]:


for i in range(0,10):
    print("English Sentence: ",eng2text(x_tr[i]))
    print('Actual Hindi Translation:', hindi2text(y_tr[i]))
    print("Machine Hindi Translation: ",decode_sequence(x_tr[i].reshape(1,max_length_src)))
    print("\n")


# In[ ]:




