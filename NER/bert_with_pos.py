'''
Implementation BERT fine-tuning.
'''
from collections import Counter
import numpy as np
import spacy
import sys
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoTokenizer, get_scheduler
from transformers import BertForTokenClassification

from NER.bert_lora import adjust_word_ids_for_empty
from NER.dataset import TransformerDataset
from NER.document import Document, read_document, write_document
from NER.evaluate import SpanEvaluator
from NER.token import Classification


class CustomBERTWithPOS(torch.nn.Module):
    def __init__(self, bert_model, num_labels, pos_vocab_size=None, dep_vocab_size=None, pos_embedding_dim=32, dep_embedding_dim=32):
        super().__init__()
        self.classes = None
        # Load BertForTokenClassification, then extract its base 'bert' model to add own classification head
        temp_model = BertForTokenClassification.from_pretrained(bert_model, num_labels=num_labels)
        self.bert_base_encoder = temp_model.bert
        print(dep_vocab_size, pos_vocab_size, pos_embedding_dim, dep_embedding_dim)
        if pos_vocab_size:
            # learnable embedding layer for POS tags
            self.pos_embedding = torch.nn.Embedding(pos_vocab_size, pos_embedding_dim)
        if dep_vocab_size:
            # learnable embedding layer for dependency tags
            self.dep_embedding = torch.nn.Embedding(dep_vocab_size, dep_embedding_dim)
        # custom classifier
        if pos_vocab_size and dep_vocab_size:
            print(
                f"Using BERT with POS and dependency embeddings: {pos_embedding_dim} and {dep_embedding_dim} dimensions respectively.")
            # If both POS and dependency embeddings are used, combine their dimensions
            self.classifier = torch.nn.Linear(temp_model.config.hidden_size +
                                              pos_embedding_dim + dep_embedding_dim, num_labels)
        elif pos_vocab_size:
            print(f"Using BERT with POS embeddings: {pos_embedding_dim} dimensions.")
            # If only POS embeddings are used
            self.classifier = torch.nn.Linear(temp_model.config.hidden_size + pos_embedding_dim, num_labels)
        elif dep_vocab_size:
            print(f"Using BERT with dependency embeddings: {dep_embedding_dim} dimensions.")
            # If only dependency embeddings are used
            self.classifier = torch.nn.Linear(temp_model.config.hidden_size + dep_embedding_dim, num_labels)
        else:
            print("Using BERT without additional embeddings.")
            # If no additional embeddings are used, use only BERT embeddings
            self.classifier = torch.nn.Linear(temp_model.config.hidden_size, num_labels)

    def labelmap(self, index):
        '''
        Returns the label for a given index.
        '''
        if index < 0 or index >= len(self.classes) or index is None:
            label = Classification.BOUNDARY()
        else:
            label = self.classes[index]
        return label

    # Arguments are passed explicitly from the training loop
    def forward(self, input_ids, attention_mask, labels, pos_tags=None, dep_tags=None):
        """ Forward pass through the model.
        Args:
            input_ids (torch.Tensor): Input token IDs.
            attention_mask (torch.Tensor): Attention mask for the input.
            labels (torch.Tensor): Labels for the tokens.
            pos_tags (torch.Tensor, optional): POS tags for the tokens.
            dep_tags (torch.Tensor, optional): Dependency tags for the tokens.

        Returns:
            dict: Contains loss and logits.
        """

        outputs = self.bert_base_encoder(input_ids=input_ids, attention_mask=attention_mask)
        bert_embeddings = outputs.last_hidden_state

        concat_list = [bert_embeddings]
        if pos_tags is not None:
            pos_embeddings = self.pos_embedding(pos_tags)
            concat_list.append(pos_embeddings)
        if dep_tags is not None:
            dep_embeddings = self.dep_embedding(dep_tags)
            concat_list.append(dep_embeddings)

        combined = torch.cat(concat_list, dim=-1)
        # Pass the combined embeddings through the classifier
        logits = self.classifier(combined)

        loss = None
        if labels is not None:
            loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, logits.shape[-1]), labels.view(-1))

        return {'loss': loss, 'logits': logits}


class CustomDataCollator:
    """Custom data collator for BERT with POS and dependency tags."""

    def __init__(self, tokenizer=None, nlp=None, include_pos=False, include_dep=False):
        if tokenizer is None:
            raise ValueError("Tokenizer must be provided for CustomDataCollator.")
        self.nlp = nlp
        self.tokenizer = tokenizer
        self.include_pos = include_pos
        self.include_dep = include_dep
        self.pos_voc = None
        self.dep_voc = None

    def __call__(self, features):
        return self.collate_fn(features)

    def collate_fn(self, batchs):
        """
        Collate function to process a batch of sentences with labels, POS tags, and dependency tags.
        As BERT uses subword tokenization, we need to ensure that labels, POS tags, and dependency tags are aligned with the tokenized inputs.

        Args:
            batchs (list): A list of tuples, where each tuple contains:
                - sentence (list of str): Tokenized sentence.
                - labels (list of int): Corresponding labels for the tokens.
                - pos_tags (list of str): POS tags for the tokens.
                - dep_tags (list of str): Dependency tags for the tokens.

        Returns:
            tuple: A tuple containing:
                - tokenized_inputs (dict): Tokenized inputs ready for BERT.
                - labels_tensor (torch.Tensor): Tensor of labels aligned with the tokenized inputs.
                - pos_tags_tensor (torch.Tensor or None): Tensor of POS tags aligned with the tokenized inputs or None if not included.
                - dep_tags_tensor (torch.Tensor or None): Tensor of dependency tags aligned with the tokenized inputs or None if not included.
        """
        sentences = [batch[0] for batch in batchs]
        labels = [batch[1] for batch in batchs]
        pos_tags = [batch[2] for batch in batchs]
        dep_tags = [batch[3] for batch in batchs]

        tokenized_inputs = self.tokenizer(
            sentences,
            truncation=True,
            is_split_into_words=True,
            padding="longest",
            return_tensors="pt"
        )

        processed_labels = []
        processed_pos_tags = []
        processed_dep_tags = []
        for i, label in enumerate(labels):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            pos_tag_ids = []
            dep_tag_ids = []
            # Iterate through the word IDs to align labels, POS tags, and dependency tags to subtokens
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                    pos_tag_ids.append(0)
                    dep_tag_ids.append(0)
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                    if self.include_pos:
                        pos = self.pos_voc.get(pos_tags[i][word_idx], 0)
                        pos_tag_ids.append(pos if pos is not None else 0)
                    if self.include_dep:
                        dep = self.dep_voc.get(dep_tags[i][word_idx], 0)
                        dep_tag_ids.append(dep if dep is not None else 0)
                else:  # Subword token, assign label of the full word
                    label_ids.append(label[word_idx] if label[word_idx] is not None else -100)
                    if self.include_pos:
                        pos = self.pos_voc.get(pos_tags[i][word_idx], 0)
                        pos_tag_ids.append(pos if pos is not None else 0)
                    if self.include_dep:
                        dep = self.dep_voc.get(dep_tags[i][word_idx], 0)
                        dep_tag_ids.append(dep if dep is not None else 0)

                previous_word_idx = word_idx

            processed_labels.append(label_ids)
            if self.include_pos:
                processed_pos_tags.append(pos_tag_ids)
            if self.include_dep:
                processed_dep_tags.append(dep_tag_ids)

        # Return a tuple: (model_inputs_dict, labels_tensor, pos_tags_tensor, dep_tags_tensor)
        if self.include_pos and self.include_dep:
            return tokenized_inputs, torch.tensor(processed_labels, dtype=torch.long), torch.tensor(processed_pos_tags, dtype=torch.long), torch.tensor(processed_dep_tags, dtype=torch.long)
        elif self.include_pos:
            return tokenized_inputs, torch.tensor(processed_labels, dtype=torch.long), torch.tensor(processed_pos_tags, dtype=torch.long), None
        elif self.include_dep:
            return tokenized_inputs, torch.tensor(processed_labels, dtype=torch.long), None, torch.tensor(processed_dep_tags, dtype=torch.long)
        else:
            return tokenized_inputs, torch.tensor(processed_labels, dtype=torch.long), None, None


def fine_tune_model(model, train_dataloader, eval_dataloader, optimizer, lr_scheduler, num_epochs, device, labelmap_fn, checkpoint_path=None):
    """
    Train the model with the provided dataloaders, optimizer, and learning rate scheduler.

    Args:
        model: The model to train.
        train_dataloader: DataLoader for the training dataset.
        eval_dataloader: DataLoader for the evaluation dataset.
        optimizer: Optimizer for training.
        lr_scheduler: Learning rate scheduler.
        num_epochs: Number of epochs to train.
        device: Device to run the training on (CPU or GPU).
        labelmap_fn: Function to map labels to their string representations.
        run: WandB run object for logging.
    """

    progress_bar = tqdm(range(num_epochs * len(train_dataloader)))
    best_f1 = -1.0
    # counter for early stopping
    patience = 3
    patience_counter = 0
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters: {num_params} out of {total_params} total parameters.")
    for epoch in range(num_epochs):
        model.train()

        total_train_loss = 0

        # unpacking of the batch from CustomDataCollator
        for batch_idx, batch in enumerate(train_dataloader):
            # batch can be (inputs, labels), (inputs, labels, pos), (inputs, labels, dep), or (inputs, labels, pos, dep)
            bert_inputs_dict, labels_tensor, pos_tags_tensor, dep_tags_tensor = prepare_batch(batch, model, device)

            # Forward pass
            outputs = model(
                input_ids=bert_inputs_dict['input_ids'],
                attention_mask=bert_inputs_dict['attention_mask'],
                labels=labels_tensor,
                pos_tags=pos_tags_tensor,
                dep_tags=dep_tags_tensor
            )

            loss = outputs['loss']
            total_train_loss += loss.item()

            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            progress_bar.update(1)

        avg_train_loss = total_train_loss / len(train_dataloader)
        print(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.4f}")

        # Evaluation phase
        model.eval()
        all_predictions, all_true_labels = [], []
        total_eval_loss = 0

        # Unpacking of the batch from CustomDataCollator for evaluation
        for batch in eval_dataloader:
            # batch can be (inputs, labels), (inputs, labels, pos), (inputs, labels, dep), or (inputs, labels, pos, dep)
            bert_inputs_dict, labels_tensor, pos_tags_tensor, dep_tags_tensor = prepare_batch(batch, model, device)

            with torch.no_grad():
                outputs = model(
                    input_ids=bert_inputs_dict['input_ids'],
                    attention_mask=bert_inputs_dict['attention_mask'],
                    labels=labels_tensor,
                    pos_tags=pos_tags_tensor,  # Pass pos_tags for forward pass
                    dep_tags=dep_tags_tensor  # Pass dep_tags for forward pass
                )

            loss = outputs['loss']
            logits = outputs['logits']
            total_eval_loss += loss.item()

            predictions = torch.argmax(logits, dim=2)

            # Flatten predictions and labels, filter out -100
            active_labels = labels_tensor.view(-1)
            # Get indices where labels are not -100
            valid_indices = (active_labels != -100).nonzero(as_tuple=True)[0]

            # Collect only valid predictions and true labels
            valid_predictions = predictions.view(-1)[valid_indices].cpu().numpy()
            valid_true_labels = active_labels[valid_indices].cpu().numpy()
            all_predictions.extend(valid_predictions)
            all_true_labels.extend(valid_true_labels)

        avg_eval_loss = total_eval_loss / len(eval_dataloader)

        # Compute metrics using your SpanEvaluator
        evaluator = SpanEvaluator(labelmap_fn, np.array(all_true_labels), np.array(all_predictions))

        accuracy = evaluator.accuracy()
        precision = evaluator.precision()
        recall = evaluator.recall()
        f1 = evaluator.f1()

        print(f"Epoch {epoch+1} Eval Loss: {avg_eval_loss:.4f}, F1: {f1:.4f}, Accuracy: {accuracy:.4f}")

        # Save best model checkpoint
        if f1 > best_f1:
            best_f1 = f1
            patience_counter = 0
            torch.save(model.state_dict(), f"{checkpoint_path}/best_model_epoch_{epoch+1}.pt")
            print(f"Saved best model with F1: {best_f1:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement in F1. Patience counter: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    return {
        "accuracy": evaluator.accuracy(),
        "precision": evaluator.precision(),
        "recall": evaluator.recall(),
        "f1": evaluator.f1()
    }


def prepare_batch(batch, model, device):
    """
    Prepare a batch for training or evaluation by moving tensors to the specified device and handling different batch formats.
    Args:
        batch (tuple): A tuple containing:
            - bert_inputs_dict (dict): Tokenized inputs for BERT.
            - labels_tensor (torch.Tensor): Labels for the tokens.
            - pos_tags_tensor (torch.Tensor, optional): POS tags for the tokens.
            - dep_tags_tensor (torch.Tensor, optional): Dependency tags for the tokens.
        model (CustomBERTWithPOS): The model instance to check for POS and dependency tags.
        device (torch.device): The device to move the tensors to (CPU or GPU).
    Returns:
        tuple: A tuple containing:
            - bert_inputs_dict (dict): Tokenized inputs for BERT on the specified device.
            - labels_tensor (torch.Tensor): Labels tensor on the specified device.
            - pos_tags_tensor (torch.Tensor or None): POS tags tensor on the specified device or None if not included.
            - dep_tags_tensor (torch.Tensor or None): Dependency tags tensor on the specified device or None if not included.
    """
    # Check the length of the batch to determine its format
    # batch can be (inputs, labels), (inputs, labels, pos), (inputs, labels, dep), or (inputs, labels, pos, dep)
    if len(batch) == 2:
        bert_inputs_dict, labels_tensor = batch
        pos_tags_tensor = dep_tags_tensor = None
    elif len(batch) == 3:
        bert_inputs_dict, labels_tensor, third = batch
        pos_tags_tensor = third if model.pos_vocab_size and not model.dep_vocab_size else None
        dep_tags_tensor = third if model.dep_vocab_size and not model.pos_vocab_size else None
    elif len(batch) == 4:
        bert_inputs_dict, labels_tensor, pos_tags_tensor, dep_tags_tensor = batch
    else:
        raise ValueError("Unexpected batch format!")
    # Move all tensors to device
    bert_inputs_dict = {k: v.to(device) for k, v in bert_inputs_dict.items()}
    labels_tensor = labels_tensor.to(device)
    pos_tags_tensor = pos_tags_tensor.to(device) if pos_tags_tensor is not None else None
    dep_tags_tensor = dep_tags_tensor.to(device) if dep_tags_tensor is not None else None

    return bert_inputs_dict, labels_tensor, pos_tags_tensor, dep_tags_tensor


def train(train_data, valid_data, checkpoint_path, pos=False, dep=False):
    """
    Main function to set up the training environment, load data, and start training.
    Args:
        train_data (str): Path to the training data file.
        valid_data (str): Path to the validation data file.
        output_file (str): Path to the output file for saving model checkpoints.
        pos (bool): Whether to include POS tags in the model.
        dep (bool): Whether to include dependency tags in the model.
    """
    device = torch.get_default_device()

    # Create vocabulary for POS and dependency tags from spaCy
    nlp, pos_voc, dep_voc, pos_vocab_size, dep_vocab_size = get_spacy_vocabs(pos=pos, dep=dep)

    # Load the dataset
    print("Loading training data...")
    with open(train_data, "r") as file:
        document = read_document(file.readlines(), "en_core_web_sm")
        # document = enrichDocument(document, nlp)
        train_dataset = TransformerDataset(document.split([".", "?", "!"]))
        print(f"Training sentences: {len(train_dataset.sentences)}")

    print("Loading validation data...")
    with open(valid_data, "r") as file:
        valid_document = read_document(file.readlines(), "en_core_web_sm")
        # valid_document = enrichDocument(valid_document, nlp)
        valid_dataset = TransformerDataset(valid_document.split([".", "?", "!"]))
        print(f"Validation sentences: {len(valid_dataset.sentences)}")

    config = {
        "output_dir": "./results_test_works",
        "epochs": 20,
        "learning_rate": 5e-4,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 16,
        "weight_decay": 0.01
    }
    # Initialize the model
    model = CustomBERTWithPOS(
        bert_model="bert-base-cased",
        num_labels=len(document.classes),
        pos_vocab_size=pos_vocab_size,
        dep_vocab_size=dep_vocab_size,
        pos_embedding_dim=32,
        dep_embedding_dim=32
    ).to(device)
    model.classes = document.classes  # Set the classes for the model

    # Initialize tokenizer and data collator
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
    custom_collator = CustomDataCollator(tokenizer=tokenizer,
                                         nlp=nlp,
                                         include_pos=pos,
                                         include_dep=dep)
    custom_collator.dep_voc = dep_voc
    custom_collator.pos_voc = pos_voc

    # Create DataLoaders
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=config["per_device_train_batch_size"],
        collate_fn=custom_collator,
        generator=torch.Generator(device=device)
    )
    eval_dataloader = DataLoader(
        valid_dataset,
        shuffle=False,
        batch_size=config["per_device_eval_batch_size"],
        collate_fn=custom_collator,
    )

    # Optimizer and Learning Rate Scheduler
    optimizer = AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])

    num_training_steps = config["epochs"] * len(train_dataloader)
    # Create a learning rate scheduler to adjust the learning rate during training
    lr_scheduler = get_scheduler(
        name="linear",
        optimizer=optimizer,
        num_warmup_steps=0.1 * num_training_steps,  # 10% warmup
        num_training_steps=num_training_steps,
    )

    # Start training
    print("Starting custom training loop...")
    fine_tune_model(
        model=model,
        train_dataloader=train_dataloader,
        eval_dataloader=eval_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        num_epochs=config["epochs"],
        device=device,
        labelmap_fn=model.labelmap,
        checkpoint_path=checkpoint_path
    )


def evaluate(checkpoint_path, test_dataset_path, output_file, map_to_words=False, pos=False, dep=False):
    """
    Evaluate the model on the given dataset.

    Args:
        model (BERTFineTuner): The BERT fine-tuner model.
        dataset_path (string): The dataset to evaluate on.
        device (torch.device): The device to run the evaluation on.
        map_to_words (bool): Whether to map predictions back to words or use subword token predictions.

    Returns:
        dict: Evaluation results including accuracy, precision, recall, and F1 score.
    """
    device = torch.get_default_device()

    nlp = spacy.load("en_core_web_sm")

    with open(test_dataset_path, "r") as file:
        document = read_document(file.readlines(), "en_core_web_sm")
        # document = enrichDocument(document, nlp)
        test_dataset = TransformerDataset(document.split([".", "?", "!"]))

    # needed to get the word ids for the tokenized sentences to map them back later
    sentences = [example[0] for example in test_dataset]
    tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
    tokenized = tokenizer(
        sentences,
        is_split_into_words=True,
        padding="longest",
        truncation=True,
        return_tensors="pt"
    )
    word_ids_list = [tokenized.word_ids(batch_index=i) for i in range(len(sentences))]
    # Create vocabulary for POS and dependency tags from spaCy
    nlp, pos_voc, dep_voc, pos_vocab_size, dep_vocab_size = get_spacy_vocabs(pos=pos, dep=dep)

    # load model from checkpoint
    model = CustomBERTWithPOS(
        bert_model="bert-base-cased",
        num_labels=len(document.classes),
        pos_vocab_size=pos_vocab_size,
        dep_vocab_size=dep_vocab_size,
        pos_embedding_dim=32,
        dep_embedding_dim=32
    ).to(device)
    model.classes = document.classes  # Set the classes for the model

    # 2. Load the saved weights
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    # 3. Set to eval mode if evaluating
    model.eval()

    custom_collator = CustomDataCollator(tokenizer, nlp, pos, dep)
    custom_collator.dep_voc = dep_voc
    custom_collator.pos_voc = pos_voc
    # Create a DataLoader for the dataset
    dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=custom_collator)

    predictions = []
    labels = []
    for batch in dataloader:
        # batch can be (inputs, labels), (inputs, labels, pos), (inputs, labels, dep), or (inputs, labels, pos, dep)
        bert_inputs_dict, labels_tensor, pos_tags_tensor, dep_tags_tensor = prepare_batch(batch, model, device)

        with torch.no_grad():
            outputs = model(
                input_ids=bert_inputs_dict['input_ids'],
                attention_mask=bert_inputs_dict['attention_mask'],
                labels=labels_tensor,  # Pass labels for loss calculation
                pos_tags=pos_tags_tensor,  # Pass pos_tags for forward pass
                dep_tags=dep_tags_tensor  # Pass dep_tags for forward pass
            )
            # Get the logits and predictions
            logits = outputs['logits']
            preds = torch.argmax(logits, dim=-1)
            predictions.extend(preds.cpu().numpy())
            labels.extend(labels_tensor.cpu().numpy())

    # Evaluate predictions based on subtoken labels
    if not map_to_words:
        all_predictions = np.concatenate(predictions)
        all_targets = np.concatenate(labels)
    # If map_to_words is True, we need to map subtoken predictions back to word-level predictions
    elif map_to_words:
        filtered_predictions = []
        filtered_labels = []

        for sent_idx, (pred_arr, label_arr, word_ids) in enumerate(zip(predictions, labels, word_ids_list)):
            # Work around for sentences with empty strings that are skipped by BERT tokenizer and lead to label mismatch
            sentence = sentences[sent_idx]
            # Adjust word_ids to account for empty strings
            adjusted_word_ids, empty_idx = adjust_word_ids_for_empty(sentence, word_ids)

            word_to_preds = {}
            word_to_labels = {}
            for idx, word_idx in enumerate(adjusted_word_ids):
                if word_idx is None:
                    continue  # skip special tokens
                # Collect all predictions and labels for each word
                word_to_preds.setdefault(word_idx, []).append(pred_arr[idx])
                word_to_labels.setdefault(word_idx, []).append(label_arr[idx])
            # Handle empty string case
            if empty_idx is not None:
                word_to_preds[empty_idx] = [2]
                word_to_labels[empty_idx] = [2]
                assert len(word_to_preds) == len(
                    sentence), f"Word to predictions mapping size {len(word_to_preds)} does not match sentence length {len(sentence)}"
            # For each word, use the majority label among its subtokens
            for word_idx in sorted(word_to_preds.keys()):
                pred_majority = Counter(word_to_preds[word_idx]).most_common(1)[0][0]
                label_majority = Counter(word_to_labels[word_idx]).most_common(1)[0][0]
                filtered_predictions.append(pred_majority)
                filtered_labels.append(label_majority)

        all_predictions = np.array(filtered_predictions)
        all_targets = np.array(filtered_labels)

    # Remove -100 labels (if any)
    idx = np.where(all_targets == -100)
    all_targets = np.delete(all_targets, idx)
    all_predictions = np.delete(all_predictions, idx)

    evaluator = SpanEvaluator(model.labelmap, all_targets, all_predictions)
    print(f"Accuracy: {evaluator.accuracy()}")
    print(f"Precision: {evaluator.precision()}")
    print(f"Recall: {evaluator.recall()}")
    print(f"F1 Score: {evaluator.f1()}")

    # write predictions to file
    if map_to_words:
        with open(output_file, "w") as f:
            # labels_mapped = [model.labelmap(label) for label in all_predictions]
            labels = []
            predicted_labels = iter(all_predictions)
            for t in document.tokens:
                if t.is_boundary:
                    labels.append(Classification.BOUNDARY())
                else:
                    labels.append(model.labelmap(next(predicted_labels)))

            doc_new = Document(document.tokens, labels)
            text = write_document(doc_new)
            f.write(text)

    return {
        "accuracy": evaluator.accuracy(),
        "precision": evaluator.precision(),
        "recall": evaluator.recall(),
        "f1": evaluator.f1()
    }


def get_spacy_vocabs(pos=False, dep=False):
    """
    Load spaCy model and create vocabularies for POS and dependency tags if requested.
    Args:
        pos (bool): Whether to include POS tags.
        dep (bool): Whether to include dependency tags.
    Returns:
        nlp (spacy.Language): Loaded spaCy model.
        pos_voc (dict or None): Vocabulary for POS tags or None if not requested.
        dep_voc (dict or None): Vocabulary for dependency tags or None if not requested.
    """
    nlp = spacy.load("en_core_web_sm")
    pos_voc = {tag: i+1 for i, tag in enumerate(nlp.get_pipe("tagger").labels)} if pos else None
    dep_voc = {tag: i+1 for i, tag in enumerate(nlp.get_pipe("parser").labels)} if dep else None
    pos_vocab_size = len(pos_voc) + 1 if pos_voc else None
    dep_vocab_size = len(dep_voc) + 1 if dep_voc else None
    return nlp, pos_voc, dep_voc, pos_vocab_size, dep_vocab_size


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python -m NER.bert_with_pos [train|eval] [args...]")
        sys.exit(1)

    mode = sys.argv[1].lower()
    if mode == "train":
        if len(sys.argv) < 5:
            print(
                "Usage for training: python -m NER.bert_with_pos train <train_data> <valid_data> <checkpoint_path> [--pos] [--dep]")
            sys.exit(1)
        print("Starting training...")
        train_data = sys.argv[2]
        valid_data = sys.argv[3]
        checkpoint_path = sys.argv[4]
        pos = "--pos" in sys.argv
        dep = "--dep" in sys.argv
        train(train_data, valid_data, checkpoint_path, pos=pos, dep=dep)
    elif mode == "eval":
        if len(sys.argv) < 5:
            print(
                "Usage for evaluation: python -m NER.bert_with_pos eval <checkpoint_path> <test_dataset_path> <output_file> [--map_to_words] [--pos] [--dep]")
            sys.exit(1)
        print("Starting evaluation...")
        checkpoint_path = sys.argv[2]
        test_dataset_path = sys.argv[3]
        output_file = sys.argv[4]
        map_to_words = "--map_to_words" in sys.argv
        pos = "--pos" in sys.argv
        dep = "--dep" in sys.argv
        evaluate(checkpoint_path, test_dataset_path, output_file, map_to_words=map_to_words, pos=pos, dep=dep)
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(1)
