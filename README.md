# SpamShield — AI Spam Detection System

SpamShield is a machine learning-based application that detects spam messages and emails using Natural Language Processing (NLP) and Multinomial Naive Bayes classification.

The application provides separate detection systems for SMS messages and emails through an interactive Streamlit interface.

## Features

- **SMS Spam Detection:** Classifies SMS messages as spam or legitimate (ham).
- **Email Spam Detection:** Identifies spam emails using their subject and message content.
- **Separate Machine Learning Models:** Uses independently trained models for SMS and email classification.
- **TF-IDF Feature Extraction:** Converts text into numerical features using Term Frequency–Inverse Document Frequency.
- **Naive Bayes Classification:** Uses Multinomial Naive Bayes for text classification.
- **Interactive Interface:** Provides a simple Streamlit application with separate Email and SMS modes.
- **Input Validation:** Handles empty or invalid inputs with user-friendly messages.
- **Example Inputs:** Allows users to test the classifiers with sample messages.
- **Clear Functionality:** Makes it easy to reset the input and results.

## Application Screenshots

### Email Spam Detection

**Spam Email**

![Email Spam Detection](screenshots/email-spam.png)

**Legitimate Email (Ham)**

![Email Ham Detection](screenshots/email-ham.png)

### SMS Spam Detection

**Spam SMS**

![SMS Spam Detection](screenshots/sms-spam.png)

**Legitimate SMS (Ham)**

![SMS Ham Detection](screenshots/sms-ham.png)

## Technologies Used

- Python
- NumPy
- Pandas
- Machine Learning
- Natural Language Processing (NLP)
- TF-IDF
- Multinomial Naive Bayes
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## Machine Learning Approach

SpamShield uses two independently trained classification pipelines.

### 1. SMS Spam Classifier

The SMS classifier is trained using labelled SMS messages.

**Dataset statistics:**

| Metric           | Value |
| ---------------- | ----: |
| Total messages   | 5,169 |
| Ham messages     | 4,516 |
| Spam messages    |   653 |
| Training samples | 4,135 |
| Testing samples  | 1,034 |

**Evaluation results:**

| Metric         |  Score |
| -------------- | -----: |
| Accuracy       | 97.58% |
| Spam Precision |   100% |
| Spam Recall    | 80.92% |
| Spam F1-score  | 89.45% |

### 2. Email Spam Classifier

The email classifier is trained using the Enron Spam Dataset.

The email subject and message body are combined to provide the classifier with more contextual information.

Missing subject and message values are handled during preprocessing. Duplicate email content is removed before training.

**Dataset statistics:**

| Metric           |  Value |
| ---------------- | -----: |
| Usable emails    | 30,463 |
| Ham emails       | 15,910 |
| Spam emails      | 14,553 |
| Training samples | 24,371 |
| Testing samples  |  6,092 |

**Evaluation results:**

| Metric    |  Score |
| --------- | -----: |
| Accuracy  | 98.29% |
| Precision | 97.95% |
| Recall    | 98.49% |
| F1-score  | 98.22% |

The evaluation uses a stratified training and testing split. The TF-IDF vocabulary is fitted only on training data to avoid data leakage.

**Note:** These scores represent performance on the respective held-out test datasets. They do not guarantee identical performance on every real-world message or email.

### Confusion Matrix — SMS Classifier

The confusion matrix illustrates the performance of the SMS spam classifier by comparing actual labels with predicted labels.

![SMS Spam Classifier Confusion Matrix](outputs/confusion_matrix.png)

## Project Structure

```text
Spam-Message-Classifier/
│
├── app.py
├── text_vectorizer.py
├── naive_bayes.py
│
├── train_model.py
├── train_email.py
│
├── inspect_email_dataset.py
├── analyze_email_dataset.py
│
├── models/
│   ├── spam_classifier.joblib
│   └── email_spam_classifier.joblib
│
├── data/
│   └── enron_spam_data.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

_The structure above describes the main project files; additional files may be present._

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Rohan7207/Spam-Message-Classifier.git
cd Spam-Message-Classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Dataset

The email classifier uses the **Enron Spam Dataset**, containing labelled spam and legitimate emails.

Dataset source:

[Enron Spam Dataset — GitHub](https://github.com/MWiechmann/enron_spam_data)

Place the downloaded CSV file at:

```text
data/enron_spam_data.csv
```

The SMS classifier uses a separate labelled SMS dataset.

## Future Scope

- Improve classification performance using additional representative datasets.
- Evaluate model performance on more diverse real-world emails and SMS messages.
- Experiment with alternative machine learning algorithms.

## Author

**Rohan Gulbet Figredo**

GitHub: [Rohan7207](https://github.com/Rohan7207)

---

_SpamShield is an educational machine learning project demonstrating text preprocessing, feature extraction and spam classification using Python._
