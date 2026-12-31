# Real-Time Bangla Hate Speech Detection

An NLP and Deep Learning based project for detecting and classifying hate speech in Bangla text through a web-based application.

## Overview

Online hate speech has become a growing concern across social media and digital communication platforms. Detecting harmful Bangla-language content presents additional challenges because of linguistic variations, informal expressions, spelling differences, and the complexity of the language.

This project explores Machine Learning, Deep Learning, and Natural Language Processing techniques to identify and classify Bangla hate speech.

It also includes a web-based detection interface built with Python and Gradio, connected to a fine-tuned Transformer model hosted on Hugging Face.

## Project Objectives

- Explore automated Bangla hate speech detection using NLP.
- Experiment with different Machine Learning and Deep Learning approaches.
- Compare classification approaches through model evaluation.
- Develop a web-based interface for real-time text classification.
- Predict hate speech categories from user-provided Bangla text.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow, Keras, PyTorch |
| NLP | Text Preprocessing, Tokenization, TF-IDF, Doc2Vec |
| Models | LSTM, GRU, SVM, Naive Bayes, Random Forest, Logistic Regression |
| Transformer | Hugging Face Transformers |
| Web Application | Gradio, HTML, CSS |
| Development | Jupyter Notebook, Google Colab |

## System Architecture

```text
          User
            |
            v
     Web Application
            |
            v
       Gradio Interface
            |
            v
      Text Tokenization
            |
            v
   Pre-trained Fine-tuned
    Transformer Model
            |
            v
     Classification
            |
            v
    Predicted Category
     + Probabilities
```

## Hate Speech Categories

The web application defines the following prediction categories:

1. Geopolitical
2. Personal
3. Political
4. Religious
5. Gender Abusive

## Machine Learning and Deep Learning Experiments

The research notebooks explore different approaches to Bangla text classification, including:

### Traditional Machine Learning

- Support Vector Machine (SVM)
- Multinomial Naive Bayes
- Random Forest
- Logistic Regression
- XGBoost

### Deep Learning

- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)
- LSTM-based classification
- GRU-based classification

### NLP and Evaluation

- Text preprocessing and tokenization
- TF-IDF and Count Vectorization
- Doc2Vec experiments
- Confusion Matrix
- ROC Curve
- Loss Function Analysis
- Model evaluation and comparison

## Project Structure

```text
bangla-hate-speech-detection/
│
├── research/
│   └── Machine Learning and Deep Learning notebooks
│
├── webapp/
│   ├── app.py
│   ├── BHSFront.html
│   └── Bangla Hate Speech Detector front with API.html
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/bangla-hate-speech-detection.git
cd bangla-hate-speech-detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Web Application

```bash
cd webapp
python app.py
```

The Gradio application will be available at:

`http://localhost:7860`

The application downloads the configured model from Hugging Face when it runs for the first time.

## Hugging Face Model

The application currently references:

[Raptor-xR/bangla-hate-speech-model](https://huggingface.co/Raptor-xR/bangla-hate-speech-model)

## Research Notebooks

The `research/` directory contains the experimental notebooks used to explore different NLP, Machine Learning, and Deep Learning approaches.

These notebooks include model experiments, preprocessing, training, and evaluation visualizations.

## Limitations

- Bangla language variations and informal expressions can affect prediction quality.
- Model predictions may not always correctly interpret context, sarcasm, or ambiguous expressions.
- Automated classifications should not be treated as definitive judgments.
- The application depends on the availability and compatibility of its hosted model.

## Future Improvements

- Improve detection of regional Bangla expressions and spelling variations.
- Expand and diversify the training dataset.
- Improve contextual understanding using advanced Bangla language models.
- Add model performance comparisons and explainability.
- Develop a more comprehensive web interface.
- Deploy the application for public access.

## Academic Project

**Course:** CSE499 – Capstone Project

**Project:** Real-Time Bangla Hate Speech Detection

Developed as an academic project exploring Natural Language Processing, Machine Learning, Deep Learning, and web-based AI applications.

---

*Built with Python, NLP, Machine Learning, Deep Learning, and Hugging Face.*