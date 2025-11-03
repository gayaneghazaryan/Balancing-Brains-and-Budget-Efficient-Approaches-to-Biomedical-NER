'''
Implementation of simple perceptron types.
'''
import torch


class LSTM(torch.nn.Module):
    '''
    Implements a simple multiclass perceptron.
    '''

    def __init__(self, feature_size, hidden_size, num_classes, bi=False, class_distribution=None):
        super().__init__()

        self.lstm_block = torch.nn.LSTM(
            feature_size, hidden_size, batch_first=True, bidirectional=bi)
        self.output = torch.nn.Linear(
            hidden_size * (2 if bi else 1), num_classes)
        self.class_weights = \
            1./torch.tensor(class_distribution) if class_distribution is not None else None

    def forward(self, x):
        return self.logits(x)

    def logits(self, x):
        '''
        Calculates logits for each class.
        '''
        hidden_layers, _ = self.lstm_block(x)
        logits = self.output(hidden_layers)
        return logits

    def predict(self, x) -> torch.Tensor | None:
        '''
        Predicts a class for the given input vector.
        '''
        if x is None:
            return None
        return torch.argmax(self(x), dim=2)

    def train_model(self, dataloader, epochs=10):
        '''
        Train the lstm on the provided dataset
        '''
        criterion = torch.nn.CrossEntropyLoss(
            weight=self.class_weights)
        optimizer = torch.optim.Adam(self.parameters(), lr=0.001)

        for _ in range(epochs):
            for data, labels in dataloader:
                optimizer.zero_grad()
                pred = self(data)
                loss = criterion(pred.transpose(1, 2), labels)
                loss.backward()
                optimizer.step()
        return True

    def save(self, path: str):
        torch.save({
            'state_dict': self.state_dict(),
            'config': {
                'feature_size': self.lstm_block.input_size,
                'hidden_size': self.lstm_block.hidden_size,
                'num_classes': self.output.out_features,
                'bi': self.lstm_block.bidirectional
            },
        }, path)

    @staticmethod
    def load(path: str, class_distribution=None):
        try:
            checkpoint = torch.load(path, map_location=torch.get_default_device())
        except:
            return None
        config = checkpoint['config']
        print(config)
        model = LSTM(**config, class_distribution=class_distribution)
        model.load_state_dict(checkpoint['state_dict'])
        return model
