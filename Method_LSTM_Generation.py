'''
Concrete MethodModule class for a specific learning MethodModule
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.method import method
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt


class Method_LSTM_Generation(method, nn.Module):
    data = None
    # it defines the max rounds to train the model
    max_epoch = 30
    # it defines the learning rate for gradient descent based optimizer for model learning
    learning_rate = 1e-3
    batch_size = 128
    
    vocab_size = 10000
    embedding_dim = 128
    hidden_size = 128

    # it defines the the MLP model architecture, e.g.,
    # how many layers, size of variables in each layer, activation function, etc.
    # the size of the input/output portal of the model architecture should be consistent with our data input and desired output
    def __init__(self, mName, mDescription):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        
        self.embedding = nn.Embedding(
            num_embeddings = self.vocab_size,
            embedding_dim = self.embedding_dim,
            padding_idx = 0
        )
        
        self.rnn = nn.LSTM(
            input_size = self.embedding_dim,
            hidden_size = self.hidden_size,
            batch_first = True
        )
        
        self.fc_layer = nn.Linear(self.hidden_size, self.vocab_size)
    # it defines the forward propagation function for input x
    # this function will calculate the output layer by layer

    def forward(self, x):
        '''Forward propagation'''
        # hidden layer embeddings
        h = self.embedding(x)
        
        output, (hidden, cell) =  self.rnn(h)
        
        last_hidden = hidden[-1]
        
        y_pred = self.fc_layer(last_hidden)
        return y_pred

    # backward error propagation will be implemented by pytorch automatically
    # so we don't need to define the error backpropagation function here

    def train(self, X, y):
        # check here for the torch.optim doc: https://pytorch.org/docs/stable/optim.html
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        # check here for the nn.CrossEntropyLoss doc: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
        loss_function = nn.CrossEntropyLoss()
        # for training accuracy investigation purpose
        loss_list = []
        accuracy_list = []
        
        X = torch.LongTensor(np.array(X))
        y = torch.LongTensor(np.array(y))
        
        train_dataset = TensorDataset(X, y)
        train_loader = DataLoader(train_dataset, batch_size = self.batch_size, shuffle = True)

        # it will be an iterative gradient updating process
        # we don't do mini-batch, we use the whole input as one batch
        # you can try to split X and y into smaller-sized batches by yourself
        for epoch in range(self.max_epoch): # you can do an early stop if self.max_epoch is too much...
            total_loss = 0.0
            correct = 0
            total = 0
            
            for batch_X, batch_y in train_loader:
                y_pred = self.forward(batch_X)
                
                train_loss = loss_function(y_pred, batch_y)
                
                optimizer.zero_grad()
                train_loss.backward()
                optimizer.step()
                
                total_loss += train_loss.item()
                
                pred_labels = y_pred.max(1)[1]
                correct += (pred_labels == batch_y).sum().item()
                total += batch_y.size(0)
            
            epoch_loss = total_loss / len(train_loader)
            epoch_accuracy = correct/total
            
            loss_list.append(epoch_loss)
            accuracy_list.append(epoch_accuracy)
            
            print('Epoch: ', epoch)
            print('Accuracy: ', epoch_accuracy)
            print('Loss: ', epoch_loss)
        
        plt.figure()
        plt.plot(loss_list)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('LSTM Text Generation Training Loss Curve')
        plt.savefig('lstm_generation_training_loss_curve.png')
        plt.close()
        
        plt.figure()
        plt.plot(accuracy_list)
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('LSTM Text Generation Training Accuracy Curve')
        plt.savefig('lstm_generation_training_accuracy_curve.png')
        plt.close()
        
    def generate(self, starting_words, max_words = 12):
        vocab = self.data["vocab"]
        index_to_word = self.data["index_to_word"]
        
        words = starting_words.lower().split()
        
        for i in range(max_words):
            input_words = words[-3:]
            input_ids = [vocab.get(word, vocab["<UNK>"]) for word in input_words]
            
            X = torch.LongTensor([input_ids])
            
            with torch.no_grad():
                y_pred = self.forward(X)
            
            next_word_id =  y_pred.max(1)[1].item()
            next_word = index_to_word.get(next_word_id, "<UNK>")
            
            words.append(next_word)
            
            if next_word in [".", "!", "?"]:
                break
        
        return " ".join(words)
    
    def run(self):
        print('method running...')
        print('--start training RNN text generator...')
        if 'vocab_size' in self.data:
            self.vocab_size = self.data['vocab_size']
        
        self.train(self.data['train']['X'], self.data['train']['y'])
        print('--start generating text...')
        
        generated_1 =  self.generate("what did the", max_words=12)
        generated_2 =  self.generate("why did the", max_words=12)
        generated_3 =  self.generate("how many programmers", max_words=12)
        
        print("Generated joke 1: ", generated_1)
        print("Generated joke 2: ", generated_2)
        print("Generated joke 3: ", generated_3)
        
        return {
            "generated_1": generated_1,
            "generated_2": generated_2,
            "generated_3": generated_3
        }
            