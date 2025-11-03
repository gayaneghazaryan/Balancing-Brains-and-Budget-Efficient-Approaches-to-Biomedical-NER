import torch


class RNN(torch.nn.Module):
    def __init__(self, feature_size, hidden_size, num_classes, bi=False, class_distribution=None):
        super().__init__()

        self.rnn_block = torch.nn.RNN(
            input_size=feature_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=bi
        )
        self.output = torch.nn.Linear(
            hidden_size * (2 if bi else 1),
            num_classes
        )

        self.class_weights = (
            1. / torch.tensor(class_distribution)
            if class_distribution is not None else None
        )

    def forward(self, x):
        hidden_layers, _ = self.rnn_block(x)
        return self.output(hidden_layers)

    def predict(self, x):
        if x is None:
            return None
        return torch.argmax(self(x), dim=2)

    def train_model(self, dataloader, epochs=10):
        criterion = torch.nn.CrossEntropyLoss(weight=self.class_weights)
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
                'feature_size': self.rnn_block.input_size,
                'hidden_size': self.rnn_block.hidden_size,
                'num_classes': self.output.out_features,
                'bi': self.rnn_block.bidirectional
            },
        }, path)

    @staticmethod
    def load(path: str, class_distribution=None):
        checkpoint = torch.load(path, map_location=torch.get_default_device())
        config = checkpoint['config']
        model = RNN(**config, class_distribution=class_distribution)
        model.load_state_dict(checkpoint['state_dict'])
        return model
