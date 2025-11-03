## Project Plan

1. Input/Output and text objects
- write functions for reading and writing
- read:
    - tranform into sequences for classification: 3-grams: make prediction for the middle word, context around the window
- write:
    - transform 3-gram prediction to original format
- test functions

2. Evaluation script
- first evaluation: evaluation for each token label
- second final evaluation: evaluation for token span
- two evaluation functions
    - f1 score
- test function

3. Basic feature extraction
- normalization? lowercase at first, future thought: keep info about upper case abreviations like A-T
- features: words, binary vector, len vocabulary size
- feature mapping function
- feature vectors are very sparse -> mapping to only cover the 1 positions

4. Baseline: <br>
    4.1 Random Labeling
    - labels: O, B-disease, I-disease
    - random choice of label for each token
    - expected baseline score: 0.3

    4.2 Perceptron
    - Code for training and saving model:
        - perceptron for multi-class classification
            - three weight vectors for three classes
        - labels: O, B-disease, I-disease
        - code: 
            - train: train the model based on pseudo code
            - save: save the model
            - load: load the model
            - plot progress
    - Code for reading saved model and testing
        - code: 
            - test: test the model

6. Advanced Methods
- feature adaption
- Markov Model?
- RNN/Transformers: Seq2Seq model
    - research SOTA methods

## Task Distribution
- week 14.04.: 
    - setting up schedule for first weeks
    - 1 and 2: SD and KE together
- week 21.04.: work on code
    - 3 and 4.1 KE
    - 4.2 SD
- week 28.04.: training and testing, think about improvements
    - Merge code for feature extraction and perceptron
    - Discussion for additional features: include positions target -2 /+2,  label as context or target word -> add information
    - Train perceptron with different feature types and see how performance changes
    - SD: adapt the perceptron to work with sparse vector representation, save and load perceptron, plot progress
    - KE: create different ways of feature representations (add features)
    - test different feature represenatations with perceptron 
- **week 05.05.**: feature adaptation and testing, finalize baseline
    - SD:
        - debugging of perceptron
        - check perceptron performance when trained on train and evaluated on train, same for dev and compare with performance when trained on train and tested on dev
    - KE:
        - add positional encoding to features and test representation
        - research for POS tagging
        - think of additional features and future ideas
    - SD and KE:
        - fix bug in the labeling logic
        - train and test perceptron:  analysis of changes in performance with different feature sets
        - in general: collect ideas for advanced methods
    - perceptron performance statistics 
- **week 12.05.**: advanced approaches planning, start working on slides
    - comment code for submission
    - data statistics
    - slide setup
    - schedule planning
    - research SOTA approaches and implementation details
    - **research idea**: How can we use deep learning models to improve our baseline?
        - BiLSTM as a model that takes context from both sides into account
        - Fine-tune BERT model on NER task
        - In what aspects does the performance of the models differ concerning the errors they make?
    - **feature enginieering**: (KE)
        - include POS tags (spaCy) of word and context: find a solution for sentences
        - use contextualized embeddings: BERT -> build based on sentences
        - numbers in token
        - new feature logic: not BoW, but single vector for each token
        - implement feature selection method: Lasso or else for finding meaningful features and deleting unnecessary features
    - **baselines**:
        - see how new features affect perceptron baseline
        - create an additional baseline that takes context into account: Hidden Markov Model or different suited simple model (SD)
    - **test for generalization**:
        - train and test model on other datasets (Proteins) or dataset with more labels to see if the architecture works in other settings
    - **organizational**: prepare the slides (set up google slides, KE): 
        - Task Description (1 slides)
        - Method (1-2 slides) 
        - Experimental Design (1 slide) TODO: data statistics (size, vocabulary, label distribution, splits) (KE) 
        - Results (1-2 slides) 
        - Next steps (1-2 slides)
            decided to explore:
            - Feature engineering improvements
            - Use of contextual embeddings (BERT)
            - BiLSTM-based sequence models
            - Fine-tuning a BERT model
            - Generalization testing on other datasets
            - Final experiments, evaluation, and documentation
- Week 19.05  
  - Set up detailed project schedule and timeline
  - Defined key research questions:  
    - How complex must a model be to perform well in NER and what do its errors reveal?  
    - Which features do different models rely on, and which are most useful for classification?  
    - Can our models generalize to other datasets?  
  - Extracted basic dataset statistics from the NCBI Disease Corpus (92% O, 4% B-DISEASE, 4% I-DISEASE)
  - Finalized project presentation slides and established evaluation metrics (F1-score for exact span matches)

- Week 26.05  
  - BERT Fine-Tuning (KE):  
    - Started fine-tuning with `bert-base-cased` to leverage case sensitivity
    - Adapted preprocessing to align subword tokenization with gold span labels
    - Began implementing LoRA for efficient fine-tuning (script incomplete at this stage)
  - BiLSTM (SD):  
    - Adapted model for PyTorch
    - Initial results: BiLSTM underperforms perceptron slightly; suspected feature and input structuring issues
  - Perceptron + POS (GG):  
    - Trained with POS-only and POS + lexical features
    - Results were poor, suggesting POS tags may lack generality for classification

- Week 02.06  
  - BERT with LoRA (KE):  
    - First fine-tuning results: F1 = 0.77; Precision = 0.79; Recall = 0.76
    - Investigated integration of POS features into BERT embeddings
  - BiLSTM (SD):  
    - Continued refining feature sets and model structure
  - RNN (GG):  
    - Corrected POS handling; saw improvements in Perceptron results
    - Implemented initial RNN model

- Week 16.06  
  - Hyperparameter Tuning:  
    - BERT: LR = 0.001, epochs = 16, weight decay = 0.01
    - Perceptron/LSTM: bug fixes and tuning led to more consistent evaluation
  - Defined structured input formats for all models (GG)

- Week 23.06  
  - Defined objective: test performance vs. model complexity vs. feature richness
  - Key Result (KE): BERT (full fine-tuning) with optimal hyperparameters reached F1 = 0.87
  - Feature Enrichment:  
    - POS and dependency features added to all models
    - No consistent improvements observed; even BERT showed minimal change (e.g., F1 = 83.41 base vs. 83.60 with POS+DEP)
  - Error Analysis:  
    - Noted poor syntactic consistency in POS/DEP annotations
    - Found that entities mostly used PROPN and ADJ, with limited variation

- Week 30.06  
  - Advanced Experiments:  
    - BERT further tested with enriched embeddings post-transformer; no significant gains
    - LoRA incompatible with custom embedding layers
  - BiLSTM (SD):  
    - Training continued on word-level span tagging strategies

- Week 07.07  
  - Consolidated results across all models:  
    - Perceptron: F1 65.8 (best with lexical + context features)
    - BiLSTM: F1 = 64.3
    - LoRA BERT: F1 = 81.6 (2% trainable params)
    - Full BERT: F1 = 83.4
  - Per-label and span-length confusion matrix analysis performed
  - Found no strong span-length bias but noted annotation inconsistencies

- Week 14.07  
  - Finalized three core hypotheses:  
    - Model complexity improves F1 performance
    - Simpler models benefit more from linguistic features (partially disproven)
    - Model ensemble can outperform weaker models
  - Perceptron failed to improve with feature enrichment
  - Resolved BERT tokenizer bug that missed empty string predictions
  - LoRA variant with `value` and `query` parameter tuning performed best

- Week 21.07  
  - Code Integration:  
    - SD prepared codebase for merging all model versions and experiments
  - Super Model (KE):  
    - Majority voting across Perceptron, BiLSTM, and BERT
    - Ensemble achieved F1 = 80.3 — outperformed simpler models but underperformed full BERT
  - Statistical Testing:  
    - Began implementing significance testing (Wilcoxon signed-rank test on 300 longest sentences)

- Week 28.07  
  - Aggregated results, graphs, and all experimental documentation


## Preliminary Schedule:
| **Week**   | **SD Tasks**                                         | **KE Tasks**               |
|------------|------------------------------------------------------|-------------------------------------------------------|
| 19.05.     | BiLSTM setup                                         | Finalize slides, implement POS feature and BERT embeddings   |
| 26.05.     | Presentation, BiLSTM implementation                  | Presentation, Feature integration, BERT-fine-tuning setup   |
| 02.06.     | BiLSTM implementation                                | Feature integration, BERT fine-tuning                |
| 16.06.     | BiLSTM training & evaluation                         | BERT fine-tuning & evaluation, Feature experiments BERT|     
| 23.06.     | Feature experiments Baseline & BiLSTM                 | Feature experiments BiLSTM & BERT |
| 30.06.     | Compare results of different models, error analysis pipeline | Generalization test on new data (BERT, BiLSTM, baseline), start report |
| 07.07.     | Error analysis, run final experiments,  write report   | Error analysis, run final experiments, write report  |
| 14.07.     | Write report + run final experiments, error analysis     | Write report, create figures, error analysis            |
| 21.07.     | Finalize code, finalize report       | Finalize report, finalize code                 |
| 28.07.     | Buffer week                                             | Buffer week                    |


## Questions
