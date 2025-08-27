# Social Media Sentiment Analysis: From Traditional ML to Deep Learning

A comprehensive sentiment analysis project that implements and compares multiple machine learning approaches, from traditional methods like Logistic Regression and Naive Bayes to advanced deep learning architectures including LSTM, BiLSTM, CNN-LSTM, and state-of-the-art Transformer models (DistilBERT).

## 🎯 Project Overview

This project performs sentiment analysis on social media data, specifically designed to classify text as positive or negative sentiment. The implementation demonstrates the evolution from traditional machine learning to modern deep learning approaches, providing detailed performance comparisons and visualizations across 6 different models.

## 🚀 Why Use Kaggle/Colab Instead of Local Setup?

### GPU Requirements
- **Deep Learning Models**: Training LSTM, BiLSTM, CNN-LSTM, and Transformer models requires significant computational power
- **Memory Requirements**: DistilBERT and other transformers need substantial VRAM (4GB+ recommended)
- **Local Limitations**: Regular laptops typically lack dedicated GPUs or have insufficient VRAM for training neural networks
- **Training Time**: Without GPU acceleration, model training can take hours or even days instead of minutes

### Recommended Platforms
1. **Kaggle Notebooks** ⭐ (Recommended)
   - Free GPU access (30+ hours/week)
   - Pre-installed libraries
   - Easy dataset integration
   - Built-in version control
   - T4/P100 GPUs available

2. **Google Colab**
   - Free tier with limited GPU access
   - Pro version for extended usage
   - Easy sharing and collaboration

3. **Local Setup** (Only if you have a dedicated GPU)
   - Requires NVIDIA GPU with 6GB+ VRAM
   - Complex environment setup
   - Longer training times even with GPU

## 🛠️ Technologies Used

### Core Libraries
- **Data Processing**: `pandas`, `numpy`, `nltk`
- **Traditional ML**: `scikit-learn`
- **Deep Learning**: `tensorflow`, `keras`
- **Transformers**: `transformers`, `datasets`
- **Embeddings**: `gensim`, `word2vec`
- **Visualization**: `matplotlib`, `seaborn`

### Models Implemented
1. **Traditional ML**
   - Logistic Regression with TF-IDF
   - Naive Bayes with TF-IDF

2. **Deep Learning**
   - LSTM with Word2Vec embeddings
   - Bidirectional LSTM (BiLSTM)
   - CNN-LSTM Hybrid

3. **Transformers**
   - DistilBERT (fine-tuned)

## 📊 Dataset

The project uses the **Sentiment140** dataset containing 1.6 million social media posts:
- **Source**: Social media posts (Twitter-like)
- **Labels**: 0 (negative), 4 (positive)
- **Format**: CSV with columns for sentiment, text, user, date, etc.
- **Size**: ~1.6M samples (large dataset requiring efficient processing)

### Dataset Structure
```
- sentiment: 0 (negative) or 4 (positive)
- text: The social media post content
- Additional metadata: user, date, query, etc.
```



## 🚀 Quick Start

### Option 1: Kaggle (Recommended)
1. Upload the notebook to Kaggle
2. Add the social media dataset
3. Turn on GPU acceleration
4. Run all cells

### Option 2: Google Colab
1. Upload notebook to Google Drive
2. Open with Colab
3. Enable GPU runtime
4. Install dependencies and run


## 🔍 Model Architectures

### 1. Traditional ML Approaches
- **TF-IDF Vectorization**: N-grams (1,2), min_df=2, max_df=0.9
- **Logistic Regression**: L2 regularization, max_iter=200
- **Naive Bayes**: Multinomial variant for text classification

### 2. Deep Learning Models

#### LSTM
```python
Input (padded sequences) → Embedding → SpatialDropout1D → LSTM(128) → Dense(64) → Dense(1)
```

#### Bidirectional LSTM
```python
Input → Embedding → SpatialDropout1D → Bidirectional(LSTM(128)) → GlobalMaxPool1D → Dense(64) → Dense(1)
```

#### CNN-LSTM Hybrid
```python
Input → Embedding → Conv1D(128,5) → MaxPooling1D → LSTM(128) → Dense(64) → Dense(1)
```

### 3. Transformer Model
- **Base Model**: DistilBERT (distilbert-base-uncased)
- **Fine-tuning**: 2 epochs, learning_rate=2e-5
- **Optimization**: AdamW with linear warmup schedule

## 📊 Performance Metrics

The project evaluates models using multiple metrics:
- **Accuracy**: Overall classification accuracy
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the receiver operating characteristic curve
- **Confusion Matrix**: Detailed classification breakdown

### Expected Results
| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| DistilBERT | ~85-90% | ~85-90% | ~90-95% |
| CNN-LSTM | ~80-85% | ~80-85% | ~85-90% |
| BiLSTM | ~78-83% | ~78-83% | ~83-88% |
| LSTM | ~76-81% | ~76-81% | ~81-86% |
| Logistic Regression | ~75-80% | ~75-80% | ~80-85% |
| Naive Bayes | ~72-77% | ~72-77% | ~77-82% |

*Note: Actual results may vary based on dataset and hyperparameters*

## 🎨 Visualizations

The project generates comprehensive visualizations:
- Confusion matrices (raw and normalized)
- ROC curves comparison
- Model performance bar charts
- Training history plots
- Class distribution analysis

## 📝 Text Preprocessing Pipeline

1. **Unicode Normalization**: Handle special characters
2. **Cleaning**: Remove URLs, mentions, hashtags, numbers
3. **Lowercasing**: Convert to lowercase
4. **Tokenization**: NLTK word tokenization
5. **Stopword Removal**: Remove common English stopwords
6. **Lemmatization**: WordNet lemmatizer
7. **Padding/Truncation**: For neural networks (maxlen=60)

## 🔧 Hyperparameters

### Deep Learning Models
- **Vocabulary Size**: 40,000 tokens
- **Sequence Length**: 60 tokens (padded/truncated)
- **Embedding Dimension**: 100 (Word2Vec) / 128 (learned)
- **Batch Size**: 256 (LSTM/BiLSTM/CNN-LSTM), 32 (DistilBERT)
- **Learning Rate**: 2e-3 (custom models), 2e-5 (DistilBERT)
- **Early Stopping**: Patience=2-3 epochs

### Traditional ML
- **TF-IDF**: max_features=default, ngram_range=(1,2)
- **Min Document Frequency**: 2
- **Max Document Frequency**: 0.9

## 🎯 Key Features

1. **Progressive Complexity**: From simple TF-IDF to state-of-the-art transformers
2. **Comprehensive Evaluation**: Multiple metrics and visualizations
3. **Reproducibility**: Fixed random seeds, version-controlled dependencies
4. **Memory Efficiency**: Optimized for large datasets
5. **Model Persistence**: Save trained models for deployment
6. **GPU Optimization**: Designed for efficient GPU utilization

## 🔄 Model Training Strategy

### Early Stopping
- Monitor validation accuracy
- Restore best weights
- Prevent overfitting

### Data Splitting
- Train: 80%
- Test: 20%
- Validation: 10% of training (for early stopping)
- Stratified sampling to maintain class balance

## 💡 Usage Examples

### Quick Inference
```python
# Load saved model
from tensorflow.keras.models import load_model
model = load_model('models/bilstm_sentiment.h5')

# Preprocess text
text = "I love this product!"
processed = preprocess_text(text)
sequence = tokenizer.texts_to_sequences([processed])
padded = pad_sequences(sequence, maxlen=60)

# Predict
prediction = model.predict(padded)[0][0]
sentiment = "positive" if prediction > 0.5 else "negative"
```

### Model Comparison
```python
# Compare all models
results_df = pd.read_csv('results/module5_optional_results.csv')
best_model = results_df.loc[results_df['acc'].idxmax()]
print(f"Best Model: {best_model['model']} (Accuracy: {best_model['acc']:.3f})")
```

## 🚨 Common Issues & Solutions

### Memory Issues
- Reduce batch_size
- Use gradient checkpointing
- Clear TensorFlow session between models

### Slow Training
- Ensure GPU is enabled
- Use mixed precision training
- Reduce sequence length if possible

### Poor Performance
- Check class imbalance
- Increase training epochs
- Tune learning rate
- Use different preprocessing

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request


## 🙏 Acknowledgments

- **Sentiment140** dataset creators
- **Hugging Face** for transformer implementations
- **TensorFlow/Keras** team for deep learning framework
- **scikit-learn** contributors for traditional ML tools

## 📚 References

1. Go, A., Bhayani, R. and Huang, L., 2009. Twitter sentiment classification using distant supervision. CS224N Project Report, Stanford.
2. Devlin, J., Chang, M.W., Lee, K. and Toutanova, K., 2018. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.
3. Sanh, V., Debut, L., Chaumond, J. and Wolf, T., 2019. DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.

## 📞 Contact

- GitHub: Abdul Mussavir (https://github.com/mussaussie)
- Email: your.email@example.com
- LinkedIn: ((https://www.linkedin.com/in/abdul-mussavir/))

---
