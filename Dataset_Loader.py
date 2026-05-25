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

class Dataset_Loader(dataset):
    data = None
    dataset_source_folder_path = None
    dataset_source_file_name = None
    
    max_vocab_size = 10000
    max_seq_length = 400
    vocab = None
    
    def __init__(self, dName=None, dDescription=None):
        super().__init__(dName, dDescription)
    
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r"[^a-zA-Z0-9']", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text.split()
    
    def read_folder(self, folder_path, label):
        X = []
        y = []
        
        for file_name in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file_name)
            
            if os.path.isfile(file_path):
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                
                tokens = self.clean_text(text)
                X.append(tokens)
                y.append(label)
        
        return X, y
    
    def build_vocab(self, X_train):
        counter = Counter()
        
        for tokens in X_train:
            counter.update(tokens)
            
        vocab = {"<PAD>": 0, "<UNK>": 1}
        
        for word, count in counter.most_common(self.max_vocab_size-2):
            vocab[word] = len(vocab)
        
        return vocab
    
    def text_to_sequence(self, tokens):
        sequence = []
        
        for word in tokens:
            sequence.append(self.vocab.get(word, self.vocab["<UNK>"]))
        
        if len(sequence)<self.max_seq_length:
            sequence = sequence + [0] * (self.max_seq_length - len(sequence))
        else:
            sequence = sequence[:self.max_seq_length]
        
        return sequence
    
    def load(self):
        print('loading text classification data...')
        
        file_path = self.dataset_source_folder_path + self.dataset_source_file_name
        
        train_pos_path = os.path.join(file_path, "train", "pos")
        train_neg_path = os.path.join(file_path, "train", "neg")
        test_pos_path = os.path.join(file_path, "test", "pos")
        test_neg_path = os.path.join(file_path, "test", "neg")
        
        X_train_pos, y_train_pos = self.read_folder(train_pos_path, 1)
        X_train_neg, y_train_neg = self.read_folder(train_neg_path, 0)
        
        X_test_pos, y_test_pos = self.read_folder(test_pos_path, 1)
        X_test_neg, y_test_neg = self.read_folder(test_neg_path, 0)
        
        X_train = X_train_pos + X_train_neg
        y_train = y_train_pos + y_train_neg
        
        X_test = X_test_pos + X_test_neg
        y_test = y_test_pos + y_test_neg
        
        self.vocab = self.build_vocab(X_train)
        
        X_train = [self.text_to_sequence(tokens) for tokens in X_train]
        X_test = [self.text_to_sequence(tokens) for tokens in X_test]
        
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_test = np.array(X_test)
        y_test = np.array(y_test)
        
        return{
            'X_train': X_train,
            'y_train': y_train,
            'X_test': X_test,
            'y_test': y_test,
            'vocab_size': len(self.vocab)
        }