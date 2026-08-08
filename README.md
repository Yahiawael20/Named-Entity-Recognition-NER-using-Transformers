# Named Entity Recognition (NER) using Transformers

A Named Entity Recognition (NER) project built using Hugging Face Transformers and PyTorch. The model is fine-tuned to identify named entities such as people, organizations, locations, and miscellaneous entities from text.

---

## Project Overview

Named Entity Recognition (NER) is one of the most important Natural Language Processing (NLP) tasks. It aims to detect and classify named entities in text into predefined categories.

In this project, a Transformer-based model is fine-tuned for token classification using the Hugging Face ecosystem.

The project covers the complete NER pipeline including:

- Data preprocessing
- Tokenization
- Label alignment
- Model fine-tuning
- Evaluation
- Inference
- Saving the trained model and tokenizer

---

## Features

- Transformer-based NER model
- Hugging Face Transformers
- PyTorch implementation
- Token-level classification
- Automatic tokenizer handling
- Model evaluation
- Ready for inference on custom text
- Saved model for future use

---

## Project Structure

```
.
├── named-entity-recognition.ipynb      # Data preprocessing and NER pipeline
├── ner-with-transformers.ipynb         # Transformer fine-tuning notebook
├── model.safetensors                   # Trained model weights
├── config.json                         # Model configuration
├── tokenizer.json                      # Tokenizer vocabulary
├── tokenizer_config.json               # Tokenizer configuration
└── README.md
```

---

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Tokenizers
- NumPy
- Pandas
- Scikit-learn
- Jupyter Notebook

---

## Workflow

### 1. Data Preparation

- Load the NER dataset
- Explore the dataset
- Prepare token labels
- Split into training and validation sets

### 2. Tokenization

The tokenizer converts each sentence into tokens while preserving alignment between words and entity labels.

### 3. Label Alignment

Since Transformer tokenizers split words into subwords, labels are aligned with the generated tokens before training.

### 4. Model Training

A pre-trained Transformer model is fine-tuned for token classification.

Training includes:

- Optimizer
- Learning rate scheduling
- Evaluation during training
- Saving the best model

### 5. Evaluation

The trained model is evaluated using standard NER metrics such as:

- Precision
- Recall
- F1-score

### 6. Inference

The saved model can recognize named entities from unseen text.

Example:

Input:

```
Barack Obama visited Paris.
```

Output:

```
Barack Obama -> PERSON
Paris -> LOCATION
```

---

## Saved Model

After training, the following files are generated:

- `model.safetensors`
- `config.json`
- `tokenizer.json`
- `tokenizer_config.json`

These files can be loaded later without retraining.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Named-Entity-Recognition.git

cd Named-Entity-Recognition
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run

Open the notebooks:

```
named-entity-recognition.ipynb
```

or

```
ner-with-transformers.ipynb
```

Run all cells to reproduce the training pipeline.

---

## Streamlit Deployment

The trained NER model is deployed using **Streamlit**, providing a simple web interface for testing the model with custom text.

The Streamlit application loads the saved Transformer model and tokenizer, then performs Named Entity Recognition on the entered text.

### Run the Streamlit Application

Make sure the required dependencies are installed:

```bash
pip install -r requirements.txt
```

Then run:

```bash
streamlit run app.py
```

The application will start locally and open in your default web browser.

You can then enter custom text and use the trained NER model to detect named entities.

### Example

Input:

```text
Barack Obama visited Paris.
```

The application will display the detected entities and their corresponding labels.

---

## Applications

Named Entity Recognition can be used in:

- Information Extraction
- Question Answering
- Search Engines
- Chatbots
- Healthcare NLP
- Legal Document Analysis
- Financial Document Processing

---

## Future Improvements

- Train on larger datasets
- Hyperparameter tuning
- Support multilingual NER
- Deploy using Streamlit
- Deploy with FastAPI
- Export to ONNX
- Real-time inference API

