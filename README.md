# NER
### Contributors
- Gayane Ghazaryan / st193878 
- Katharina Engel / st192837 / Katha
- Sven Dorst / st196138 / NecroDevelopment
## How to run
### Setup
Recommended use with Python 3.12. All commands should be run from the base path.

To install all necessary packages and external models, run
```bash
pip install -r requirements.txt
```
If you want to use CUDA, make you sure you have a compatible torch version installed (tested with CUDA 11.8)

To test your installation, run
```bash
python3 -m unittest discover NER/tests
```

---

### Evaluation
#### To evaluate a predicted dataset against the gold standard, run
```bash
python3 -m NER.evaluate <path_to_gold> [<path_to_predicted>] [--length-wise|-l]
```
- `path_to_gold`: Path to the gold standard dataset in IOB format. 
- `path_to_predicted`: Path to the predicted dataset in IOB format. If not given, a random classification is used instead.
- `--length-wise`: If set, also evaluates metrics separately per span length.

---

### Perceptron and RNN models

#### To run and evaluate models in multiple configurations, run

```bash
python3 -m NER.trainer <output_directory> [configurations...] [--quiet|-q]
```
- `output_directory`: Path where results will be stored. 
- `configurations`: List of model configurations. 
- `--quiet`: If set, suppresses console output.

Configurations need to be give in the form *model*_*featureset*, e.g. "lstm_word+caps". If no configurations are given, all possible configurations are run by default.

- The available models are `slp`,`rnn`,`birnn`,`lstm`,`bilstm`,`gru` and `bigru`.
- The available features are `word`,`ctx`,`caps`,`num`,`hyp`,`pos`,`dep`,`all`.

To run a custom configration (e.g. different hyperparameters), you should create your own `TrainingConfig`.

---

### BERT with LoRA (Low-Rank Adaptation)

Hyperparamters need to be adapted in the the train function.

#### To train a BERT model with LoRA:
```bash
python3 -m NER.bert_lora train <train_file> <dev_file> <output_dir>
```
- `<train_file>`: Path to the training dataset in IOB format.
- `<dev_file>`: Path to the validation dataset in IOB format.
- `<output_dir>`: Directory where the trained model and checkpoints will be saved.

#### To evaluate a trained BERT LoRA model:
```bash
python3 -m NER.bert_lora eval <model_dir> <test_file> <output_file> [--map_to_words]
```
- `<model_dir>`: Directory containing the trained model checkpoint.
- `<test_file>`: Path to the test dataset in IOB format.
- `<output_file>`: File where predictions will be written.
- `--map_to_words`: (Optional) Map subword predictions to words.

---

### BERT with POS and Dependency Features

Hyperparamters need to be adapted in the the train function.

#### To train a BERT model with POS/DEP features:
```bash
python3 -m NER.bert_with_pos train <train_data> <valid_data> <checkpoint_path> [--pos] [--dep]
```
- `<train_data>`: Path to the training dataset.
- `<valid_data>`: Path to the validation dataset.
- `<checkpoint_path>`: Path to save the trained model.
- `--pos`: (Optional) Include POS tag embeddings.
- `--dep`: (Optional) Include dependency tag embeddings.

#### To evaluate a BERT POS/DEP model:
```bash
python3 -m NER.bert_with_pos eval <checkpoint_path> <test_dataset_path> <output_file> [--map_to_words] [--pos] [--dep]
```
- `<checkpoint_path>`: Path to the trained model checkpoint.
- `<test_dataset_path>`: Path to the test dataset.
- `<output_file>`: File where predictions will be written.
- `--map_to_words`: (Optional) Map subword predictions to words.
- `--pos`: (Optional) Use POS tag embeddings (must match training).
- `--dep`: (Optional) Use dependency tag embeddings (must match training).

---

### Super Model (Majority Voting Ensemble)

The Super Model combines predictions from multiple models using majority voting to produce final labels.

#### To create ensemble predictions with the Super Model:
```bash
python3 -m NER.super_model <gold_labels_file> <output_dir_with_predictions>
```
- `<gold_labels_file>`: Path to the gold standard labels (used for evaluation).
- `<output_dir_with_predictions>`: Path to the directory containing prediction files from different models (e.g., `.iob` files).

The script will:
- Load predictions from all specified files.
- Perform majority voting for each token/word.
- Output the final ensemble predictions and evaluation metrics.

---

### Statistical Significance Evaluation

The statistics module allows you to compare the performance of different models and test for statistical significance.

#### To run statistical significance tests:
```bash
python3 -m NER.statistics <path_to_gold_file> <output_dir_with_predictions>
```
- `<path_to_gold_file>`: Path to the gold standard file.
- `<output_dir_with_predictions>`: Directory containing prediction files from different models.

The script will:
- Load all prediction files from the specified directory.
- Compute overall and per-sentence F1 scores for each model.
- Compare models pairwise using t-tests and Wilcoxon signed-rank tests.
- Report effect sizes and statistical significance.

**Note:**  
- Ensure that all prediction files are in the correct format and correspond to the same test set.
- The number of classes and label mappings must be consistent across models for valid comparison.

---

### Error Analysis
Allows investigation of systematic misclassification. 
#### To run the error analysis, use
```bash
python3 -m NER.analysis.error_analysis <path_to_gold> [<path_to_predicted>]
```
- `path_to_gold`: Path to the gold standard dataset in IOB format. 
- `path_to_predicted`: Path to the predicted dataset in IOB format. If not given, a single-corpus analysis is used instead.

The script will:
- Create a confusion matrix between predicted and actual labels.
- Create a confusion matrix between predicted and actual span lengths.
- Show the F1-score in relation to different span-lengths.
- Create a confusion matrix between labels and POS/dependency tags.

## Project Plan

See [Project Plan](project_plan.md) for our project plan and schedule.