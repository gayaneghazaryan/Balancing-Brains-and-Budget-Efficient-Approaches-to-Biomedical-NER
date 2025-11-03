'''
Implementation BERT fine-tuning with LORA.
'''
from collections import Counter
import numpy as np
from peft import LoraConfig, TaskType
from peft import get_peft_model
import spacy
import sys
import torch
from transformers import AutoTokenizer
from transformers import (BertForTokenClassification, TrainingArguments, Trainer, EvalPrediction, EarlyStoppingCallback)

from NER.dataset import TransformerDataset
from NER.document import Document, read_document, write_document
from NER.evaluate import SpanEvaluator
from NER.token import Classification


class BERTFineTuner(torch.nn.Module):
    '''
    Implements BERT fine-tuning for NER tasks.
    '''

    def __init__(self, bert_model, num_classes, config):
        super().__init__()
        # Initialize the BERT model for token classification
        self.bert = BertForTokenClassification.from_pretrained(bert_model, num_labels=num_classes)
        self.tokenizer = AutoTokenizer.from_pretrained(bert_model)
        # Lora configuration for parameter-efficient fine-tuning
        # query and value modules are targeted for LoRA
        self.lora_config = LoraConfig(r=8,
                                      lora_alpha=16,
                                      target_modules=["query", "value"],
                                      lora_dropout=0.1,
                                      bias="none",
                                      task_type=TaskType.TOKEN_CLS
                                      )
        # Apply LoRA to the BERT model to apply fine-tuning with fewer parameters
        self.peft_model = get_peft_model(self.bert, self.lora_config)
        self.peft_model.print_trainable_parameters()
        self.peft_model.print_trainable_parameters()
        self.config = config

        self.training_args = TrainingArguments(output_dir=config["output_dir"],
                                               eval_strategy="epoch",
                                               save_strategy="epoch",
                                               report_to=None,
                                               learning_rate=self.config["learning_rate"],
                                               per_device_train_batch_size=self.config["per_device_train_batch_size"],
                                               per_device_eval_batch_size=self.config["per_device_eval_batch_size"],
                                               num_train_epochs=self.config["epochs"],
                                               weight_decay=self.config["weight_decay"],
                                               logging_dir="./logs",
                                               save_total_limit=2,
                                               label_names=["labels"],
                                               load_best_model_at_end=True,
                                               metric_for_best_model="f1",
                                               greater_is_better=True,
                                               no_cuda=torch.mps.is_available() or not torch.cuda.is_available(),
                                               dataloader_pin_memory=False,
                                               )
        self.classes = None

    def labelmap(self, index):
        '''
        Returns the label for a given index.
        '''
        if index < 0 or index >= len(self.classes) or index is None:
            label = Classification.BOUNDARY()
        else:
            label = self.classes[index]
        return label

    def compute_metrics(self, model_output: EvalPrediction):
        '''
        Computes metrics for the predictions.
        '''
        # convert to integer arrays
        predictions = np.argmax(model_output.predictions, axis=2)
        targets = model_output.label_ids
        targets = targets.reshape(-1)
        predictions = predictions.reshape(-1)

        # remove -100 labels used for padding
        idx = np.where(targets == -100)
        new_targets = np.delete(targets, idx)
        new_predictions = np.delete(predictions, idx)
        # create a span evaluator for final prediction evaluation
        evaluator = SpanEvaluator(
            self.labelmap, new_targets, new_predictions)

        return {
            "span_acc": evaluator.accuracy(),
            "precision": evaluator.precision(),
            "recall": evaluator.recall(),
            "f1": evaluator.f1()
        }

    def fine_tuning(self, train_ds, dev_ds, checkpoint_path):
        '''
        Fine-tune the BERT model on the given datasets.
        Args:
            train_ds (TransformerDataset): Training dataset.
            dev_ds (TransformerDataset): Validation dataset.
            config (dict): Configuration for training.
        '''
        # create a custom data collator
        custom_collator = CustomDataCollator(tokenizer=self.tokenizer)
        # Initialize the Trainer with the lora model
        trainer = Trainer(
            model=self.peft_model,
            args=self.training_args,
            train_dataset=train_ds,
            eval_dataset=dev_ds,
            tokenizer=self.tokenizer,
            data_collator=custom_collator,
            compute_metrics=self.compute_metrics,  # F1 score, precision, Recall
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]  # introduce early stopping
        )
        # Start training
        trainer.train()
        # Save the model and tokenizer
        full_model = self.peft_model.merge_and_unload()
        full_model.save_pretrained(checkpoint_path)
        self.tokenizer.save_pretrained(checkpoint_path)


class CustomDataCollator:
    def __init__(self, tokenizer=None):
        if tokenizer is None:
            raise ValueError("Tokenizer must be provided for CustomDataCollator.")
        self.tokenizer = tokenizer

    def __call__(self, features):
        return self.collate_fn(features)

    def collate_fn(self, batchs):
        """
        Custom collate function to handle tokenization and label preparation.
        """
        # Tokenize documents and prepare labels
        sentences = [batch[0] for batch in batchs]  # Extract sentences from the batch
        labels = [batch[1] for batch in batchs]  # Extract labels from the batch

        # use BERT tokenizer, padding to the longest sequence in batch
        tokenized_inputs = self.tokenizer(
            sentences,
            truncation=True,
            is_split_into_words=True,
            padding="longest",
            return_tensors="pt"
        )

        # Process labels to match tokenized inputs to handle subword tokenization
        processed_labels = []
        for i, label in enumerate(labels):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []

            for word_idx in word_ids:
                # exta label for padded or special tokens
                if word_idx is None:
                    label_ids.append(-100)
                # if the word index is different from the previous one, we are at a new word
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    label_ids.append(label[word_idx] if label[word_idx] is not None else -100)
                previous_word_idx = word_idx
            processed_labels.append(label_ids)
        tokenized_inputs["labels"] = torch.tensor(processed_labels, dtype=torch.long)

        return tokenized_inputs


def training(train_dataset_path, valid_dataset_path, checkpoint_path):

    # load nlp for document enrichment
    nlp = spacy.load("en_core_web_sm")
    # config for training
    config = {
        "output_dir": "./results_test_works",
        "epochs": 15,
        "learning_rate": 1e-3,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 16,
        "weight_decay": 0.01
    }

    # Load the dataset
    with open(train_dataset_path, "r") as file:
        document = read_document(file.readlines(), "en_core_web_sm")
        # document = enrichDocument(document, nlp)
        train_dataset = TransformerDataset(document.split([".", "?", "!"]))

    with open(valid_dataset_path, "r") as file:
        valid_document = read_document(file.readlines(), "en_core_web_sm")
        # valid_document = enrichDocument(valid_document, nlp)
        valid_dataset = TransformerDataset(valid_document.split([".", "?", "!"]))

    # Initialize the fine-tuner
    fine_tuner = BERTFineTuner("bert-base-cased", num_classes=len(document.classes), config=config)
    fine_tuner.classes = document.classes

    fine_tuner.fine_tuning(train_dataset, valid_dataset, checkpoint_path)


def evaluate(checkpoint_path, test_dataset_path, output_file_name, map_to_words=False):
    """
    Evaluate the model on the given dataset.

    Args:
        checkpoint_path (str): Path to the model checkpoint.
        test_dataset_path (str): Path to the test dataset in .iob format.
        device (torch.device): Device to run the evaluation on.
        output_file_name (str): Name of the output file to save predictions.
        map_to_words (bool): Whether to map subtoken labels back to word labels.

    Returns:
        dict: Evaluation results including accuracy, precision, recall, and F1 score.
    """
    device = torch.get_default_device()

    with open(test_dataset_path, "r") as file:
        document = read_document(file.readlines())
        test_dataset = TransformerDataset(document.split([".", "?", "!"]))

    # needed to get the word ids for the tokenized sentences to map them back later
    sentences = [example[0] for example in test_dataset]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    tokenized = tokenizer(
        sentences,
        is_split_into_words=True,
        padding="longest",
        truncation=True,
        return_tensors="pt"
    )
    word_ids_list = [tokenized.word_ids(batch_index=i) for i in range(len(sentences))]

    def labelmap(index):
        '''
        Returns the label for a given index.
        '''
        if index < 0 or index >= len(document.classes) or index is None:
            label = Classification.BOUNDARY()
        else:
            label = document.classes[index]
        return label

    # load model from checkpoint
    model = BertForTokenClassification.from_pretrained(
        checkpoint_path, num_labels=len(document.classes), device_map="cpu")
    model = model.to(device)
    custom_collator = CustomDataCollator(tokenizer=tokenizer)
    # Create a DataLoader for the dataset
    dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=custom_collator)

    predictions = []
    labels = []

    with torch.no_grad():
        for batch in dataloader:
            inputs = {key: val.to(device) for key, val in batch.items()}
            outputs = model(**inputs)
            logits = outputs.logits

            preds = torch.argmax(logits, dim=-1)
            predictions.extend(preds.cpu().numpy())
            labels.extend(inputs['labels'].cpu().numpy())

    # keep subtoken labels
    if not map_to_words:
        all_predictions = np.concatenate(predictions)
        all_targets = np.concatenate(labels)

    # Map the subtokens labels back to words labels if map_to_words is True
    elif map_to_words:
        filtered_predictions = []
        filtered_labels = []
        for sent_idx, (pred_arr, label_arr, word_ids) in enumerate(zip(predictions, labels, word_ids_list)):

            # Work around for sentences with empty strings that are skipped by BERT tokenizer and lead to label mismatch
            sentence = sentences[sent_idx]
            # Adjust word_ids to account for empty strings
            adjusted_word_ids, empty_idx = adjust_word_ids_for_empty(sentence, word_ids)

            # Do the majority vote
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

    # Remove -100 labels
    idx = np.where(all_targets == -100)
    all_targets = np.delete(all_targets, idx)
    all_predictions = np.delete(all_predictions, idx)

    evaluator = SpanEvaluator(labelmap, all_targets, all_predictions)
    print(f"Accuracy: {evaluator.accuracy()}")
    print(f"Precision: {evaluator.precision()}")
    print(f"Recall: {evaluator.recall()}")
    print(f"F1 Score: {evaluator.f1()}")

    # write predictions to file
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
                    labels.append(labelmap(next(predicted_labels)))

            doc_new = Document(document.tokens, labels)
            text = write_document(doc_new)
            f.write(text)

    return {
        "accuracy": evaluator.accuracy(),
        "precision": evaluator.precision(),
        "recall": evaluator.recall(),
        "f1": evaluator.f1()
    }


def adjust_word_ids_for_empty(sentence, word_ids):
    """
    If an empty string '' is in the sentence, this function shifts word_ids so that subsequent 
    tokens aren't misaligned due to the tokenizer skipping the empty word.

    Args:
        sentence: list of words in the sentence
        word_ids: list of word_ids corresponding to the sentence

    Returns:
        adjusted_word_ids: list of shifted word_ids
        empty_idx: index of the empty string (or None if not found)
    """
    if "" not in sentence:
        return word_ids, None

    # find the index of the empty string
    empty_idx = sentence.index("")

    adjusted_word_ids = []
    for wid in word_ids:
        if wid is None:
            adjusted_word_ids.append(None)
        elif wid >= empty_idx:
            # Shift word_ids that came after the empty token
            adjusted_word_ids.append(wid + 1)
        else:
            adjusted_word_ids.append(wid)

    return adjusted_word_ids, empty_idx


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python3 -m NER.bert_lora [train|eval] [args...]")
        sys.exit(1)

    mode = sys.argv[1].lower()
    # training mode
    if mode == "train":
        if len(sys.argv) != 5:
            print("Usage: python3 -m NER.bert_lora train train_file dev_file output_dir")
            sys.exit(1)

        train_file = sys.argv[2]
        dev_file = sys.argv[3]
        output_dir = sys.argv[4]
        training(train_file, dev_file, output_dir)

    # evaluation mode
    elif mode == "eval":
        if len(sys.argv) < 5:
            print("Usage: python3 -m NER.bert_lora eval model_dir test_file output_file [--map_to_words]")
            sys.exit(1)

        model_dir = sys.argv[2]
        test_file = sys.argv[3]
        output_file = sys.argv[4]
        map_to_words = "--map_to_words" in sys.argv
        evaluate(model_dir, test_file, output_file, map_to_words)

    else:
        print("Unknown mode. Use 'train' or 'eval'.")
        sys.exit(1)
