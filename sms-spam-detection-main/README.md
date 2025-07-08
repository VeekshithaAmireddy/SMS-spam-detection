# 📱 SMS Spam Detection using Machine Learning

## 📌 Overview
This project focuses on building a machine learning model to detect whether an SMS message is **spam** or **ham** (not spam). It uses natural language processing (NLP) techniques and supervised learning algorithms to classify messages based on their content.

## 🧠 Techniques Used
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Multinomial Naive Bayes Classifier
- Logistic Regression, SVM (optional comparisons)

## 📂 Dataset
- Source: [UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- The dataset contains **5,574** SMS messages labeled as **spam** or **ham**

## 🛠️ Tools & Libraries
- Python
- Pandas & NumPy
- Scikit-learn
- NLTK
- Matplotlib / Seaborn (for visualizations)

## 🔄 Workflow
1. **Data Loading**: Loaded SMS message dataset using pandas.
2. **Text Preprocessing**:
   - Lowercasing
   - Removing punctuation & stop words
   - Stemming (using NLTK)
3. **Feature Extraction**:
   - Applied **TF-IDF Vectorizer** to convert text into numerical form.
4. **Model Training**:
   - Trained **Multinomial Naive Bayes** classifier
   - Also tested **Logistic Regression** and **SVM** for performance comparison.
5. **Evaluation**:
   - Measured **Accuracy**, **Precision**, **Recall**, **Confusion Matrix**

## 📊 Results
- Achieved high accuracy (>95%) using Multinomial Naive Bayes.
- The model effectively detects spam messages from unseen data.

## 📸 Output Screenshots
| Message Text Example | Predicted Label |
|----------------------|-----------------|
| "Congratulations! You have won a prize..." | Spam |
| "Can we meet at 6?" | Ham |

![Confusion Matrix](screenshots/confusion_matrix.png)
![TF-IDF Vectorizer Output](screenshots/tfidf_output.png)

## 🎥 Video Explanation (Optional)
*A video walkthrough of the project is availabl*
