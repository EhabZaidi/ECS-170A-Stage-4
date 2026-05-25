'''
Concrete IO class for a specific dataset
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.dataset import dataset
import numpy as np
import os
import re
from collections import Counter

class Dataset_Loader_Generation(dataset):
    data = None
    dataset_source_folder_path = None
    dataset_source_file_name = None
    
    max_vocab_size = 10000
    sequence_length = 3
    vocab = None
    index_to_word = None
    
    def __init__(self, dName=None, dDescription=None):
        super().__init__(dName, dDescription)
    
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r"[^a-zA-Z0-9']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text.split()
    
    def read_jokes(self, file_path):
        jokes = []
        
        if os.path.isfile(file_path):
            with open(file_path, "r", encoding = "utf-8", errors = "ignore") as f:
                lines = f.readlines()
                
            for line in lines:
                tokens = self.clean_text(line)
                
                if len(tokens)>self.sequence_length:
                    jokes.append(tokens)
        
        return jokes
    
    def build_vocab(self, X_train):
        counter = Counter()
        
        for tokens in X_train:
            counter.update(tokens)
            
        vocab = {"<PAD>": 0, "<UNK>": 1}
        
        for word, count in counter.most_common(self.max_vocab_size-2):
            vocab[word] = len(vocab)
        
        return vocab
    
    def word_to_index(self, word):
        return self.vocab.get(word, self.vocab["<UNK>"])
    
    
    def load(self):
        print('loading text generation data...')
        
        file_path = self.dataset_source_folder_path + self.dataset_source_file_name
        
        jokes = self.read_jokes(file_path)
        
        self.vocab = self.build_vocab(jokes)
        self.index_to_word = {index: word for word, index in self.vocab.items()}
        
        X_train = []
        y_train = []
        
        for joke in jokes:
            for i in range(len(joke) - self.sequence_length):
                input_words = joke[i:i+ self.sequence_length]
                target_word = joke[i + self.sequence_length]
                
                X_train.append([self.word_to_index(word) for word in input_words])
                y_train.append(self.word_to_index(target_word))
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        
        return{
            'X_train': X_train,
            'y_train': y_train,
            'vocab_size': len(self.vocab),
            'vocab': self.vocab,
            'index_to_word': self.index_to_word
        }