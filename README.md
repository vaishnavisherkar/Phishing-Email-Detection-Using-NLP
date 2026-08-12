# AI-Driven Phishing Email Detection Using NLP

This project detects phishing emails using Natural Language Processing and metadata features. It features a machine learning pipeline for text preprocessing, feature engineering, and model training, along with a user-friendly web interface using Flask.

## Project Structure

- `app.py`: The main Flask application that serves the web interface and handles predictions using the trained model.
- `src/`: Contains the source code for the machine learning pipeline:
  - `data_loader.py`: Handles loading the dataset.
  - `preprocessing.py`: Implements text cleaning and preprocessing (removing HTML, URLs, stop words, etc.).
  - `feature_engineering.py`: Responsible for extracting TF-IDF and metadata features (e.g., word count, URL count).
  - `train_models.py`: Script to train the machine learning models.
  - `evaluate.py`: Evaluates the trained model's performance.
- `models/`: Stores the trained models (e.g., `random_forest.pkl`, `tfidf_vectorizer.pkl`).
- `dataset/`: Directory for the training and testing datasets.
- `static/` & `templates/`: Contains HTML templates and static assets for the Flask web application.
- `requirements.txt`: Lists the Python dependencies required to run the project.

## Features

- **Text Preprocessing**: Cleans emails by removing HTML tags, URLs, numbers, punctuation, and stop words using `nltk`.
- **Feature Extraction**: Uses TF-IDF for text features and extracts additional metadata like email length, word count, URL count, and the presence of common phishing phrases.
- **Machine Learning**: Utilizes a Random Forest classifier (and potentially other models) to predict whether an email is legitimate or phishing.
- **Web Interface**: Provides a web frontend built with Flask to input email text and get real-time predictions with confidence scores.

## Installation & Setup

1. **Activate Virtual Environment** (optional but recommended):
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application**:
   ```bash
   python app.py
   ```

4. **Access the Web Interface**:
   Open your web browser and navigate to `http://127.0.0.1:5000/`.
