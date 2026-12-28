# SMS spam detection

Classifying SMS messages as spam or ham with TF-IDF and scikit-learn, and comparing ten classifiers on the same split.

## Data

`spam (1).csv`, the UCI SMS Spam Collection: 5,572 messages, 403 of them duplicates, leaving 5,169 after deduplication. 87% ham, 13% spam.

## What the notebook does

- Cleans the data: drops the empty unnamed columns, renames them to target and text, encodes the labels, and removes duplicates.
- Explores message length: spam messages average 138 characters against 70 for ham.
- Preprocesses the text: lowercase, tokenise, keep alphanumeric tokens, drop stopwords and punctuation, Porter stemming.
- Compares bag-of-words and TF-IDF (3,000 features) across Gaussian, Multinomial and Bernoulli naive Bayes. Multinomial naive Bayes with TF-IDF gets 97.7% accuracy and precision 1.00.
- Trains ten classifiers on the same features (SVC, k-nearest neighbours, naive Bayes, extra trees, random forest, logistic regression, gradient boosting, AdaBoost, bagging and a decision tree) and compares them on accuracy and precision. SVC is the best single model at 98.2% accuracy and 98.4% precision.
- Puts SVC, Multinomial naive Bayes and extra trees into a soft-voting ensemble: 98.4% accuracy and 99.2% precision.
- Saves the TF-IDF vectoriser and the naive Bayes model with pickle (`vectorizer (1).pkl` and `model (2).pkl`).

## Running it

```
pip install pandas numpy scikit-learn nltk wordcloud matplotlib seaborn
jupyter notebook "FINAL SMS SPAM DETECTION.ipynb"
```

NLTK's `punkt` and `stopwords` are downloaded inside the notebook. All files sit in the `sms-spam-detection-main` folder.
