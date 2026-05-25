'''
Concrete MethodModule class for a specific learning MethodModule
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.method import method
from local_code.stage_4_code.Evaluate_Accuracy import Evaluate_Accuracy
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt


class Method_LSTM_Classification(method, nn.Module):
    data = None
    # it defines the max rounds to train the model
    max_epoch = 10
    # it defines the learning rate for gradient descent based optimizer for model learning
    learning_rate = 1e-3
    batch_size = 64
    
    vocab_size = 10000
    embedding_dim = 128
    hidden_size = 128
    num_classes = 2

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
            batch_first = True,
            bidirectional = True
        )
        
        self.dropout = nn.Dropout(0.3)
        self.fc_layer = nn.Linear(self.hidden_size*2, self.num_classes)
    # it defines the forward propagation function for input x
    # this function will calculate the output layer by layer

    def forward(self, x):
        '''Forward propagation'''
        # hidden layer embeddings
        h = self.embedding(x)
        
        output, (hidden, cell) =  self.rnn(h)
        
        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]
        
        last_hidden = torch.cat((forward_hidden, backward_hidden), dim=1)
        last_hidden = self.dropout(last_hidden)
        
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
        accuracy_evaluator = Evaluate_Accuracy('training evaluator', '')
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
        plt.title('LSTM Text Classification Training Loss Curve')
        plt.savefig('lstm_classification_training_loss_curve.png')
        plt.close()
        
        plt.figure()
        plt.plot(accuracy_list)
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('LSTM Text Classification Training Accuracy Curve')
        plt.savefig('lstm_classification_training_accuracy_curve.png')
        plt.close()
        
    def test(self, X):
        X = torch.LongTensor(np.array(X))
        
        test_dataset = TensorDataset(X)
        test_loader = DataLoader(test_dataset, batch_size = self.batch_size, shuffle = False)
        
        all_pred_y = []
        
        with torch.no_grad():
            for batch in test_loader:
                batch_x = batch[0]
                
                y_pred = self.forward(batch_x)
                pred_labels = y_pred.max(1)[1]
                
                all_pred_y.extend(pred_labels.numpy())
        
        return np.array(all_pred_y)
    
    def run(self):
        print('method running...')
        print('--start training RNN text classifier...')
        if 'vocab_size' in self.data:
            self.vocab_size = self.data['vocab_size']
        
        self.train(self.data['train']['X'], self.data['train']['y'])
        print('--start testing RNN text classifier...')
        pred_y = self.test(self.data['test']['X'])
        return {'pred_y': pred_y, 'true_y': self.data['test']['y']}
            