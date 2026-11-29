                                                Ezra Mayurga - 2802481626
                                                  OPEN IN GOOGLE COLAB
                                                  
Sarcasm Detection in News Headlines with LSTM
Deep Learning course project. An LSTM model that reads a news headline and predicts whether it is sarcastic or not.

                                                    **1. Introduction**
Sequential data is data where the order matters. Text is a good example: "not good" and "good, not" can mean different things, so the model has to read the words in order.
A basic RNN reads a sequence step by step and keeps a hidden state as memory. The problem is the vanishing gradient: when a sentence is long, the model forgets the early words. LSTM (Long Short-Term Memory) fixes this with a cell state (long-term memory) and three gates:

Gate	Job
Forget gate	decides what old information to remove
Input gate	decides what new information to store
Output gate	decides what to send out as the hidden state

In this project I use an LSTM because sarcasm often depends on the whole sentence. The meaning is only clear when the model connects the start of the headline with the end.


                                                    **2. Case Description**

Problem: 
Sarcasm detection. Given a news headline, classify it as sarcastic (1) or not sarcastic (0).

Sarcasm and ironic humor are a big part of how Gen Z talks online (memes, comments, captions).
It is hard for machines, because sarcastic sentences often use positive words to say something negative.
It is useful for social media monitoring, sentiment analysis, and content moderation, where a sarcastic comment can be misread as a real compliment.

Task type: binary text classification.
Model: Embedding → LSTM(64) → Dropout → Dense → Sigmoid


                                                    **3. Data Description**

Source: News Headlines Dataset for Sarcasm Detection by Rishabh Misra, on Kaggle: https://www.kaggle.com/datasets/rmisra/news-headlines-dataset-for-sarcasm-detection

Sarcastic headlines come from TheOnion, a website that writes satirical versions of the news.
Non-sarcastic headlines come from HuffPost, a real news website.
Because the headlines are written by professionals, there are few spelling mistakes, and each headline is self-contained (no context from replies is needed).

Size: about 28,600 headlines (im using the newest file which is the V2 file)

Columns:
Column	Meaning
headline	the text of the headline (used as input)
is_sarcastic	label: 1 = sarcastic, 0 = not sarcastic (used as target)
article_link	link to the article (not used)

Preprocessing:
Kept only headline and is_sarcastic, removed missing values and duplicated headlines.
Lowercased the text.
Stratified split: 70% train, 15% validation, 15% test.
Tokenization with TextVectorization (vocabulary of the 10,000 most common words, learned from the train set only).
Padding or cutting every headline to the same length (95th percentile of the headline length in words).


                                                    **4. Performance Analysis**

Metrics: accuracy, precision, recall, F1-score, and the confusion matrix on the test set.

Results (fill in after running the notebook)

Split	Accuracy
Train	... %
Validation	... %
Test	... %
Class	Precision	Recall	F1-score
Not sarcastic	...	...	...
Sarcastic	...	...	...

Analysis (guide for what to write with your own numbers)

Overall accuracy. State the test accuracy. Since the two classes are roughly balanced, accuracy is a fair metric here.
Overfitting check. Compare train accuracy with validation and test accuracy. A big gap (train much higher) means overfitting. Mention what dropout and early stopping did.
Learning curves. Say at which epoch the validation loss stopped improving.
Per-class results. Which class has lower recall? Does the model miss sarcastic headlines or flag normal ones as sarcastic?
Error analysis. Look at the wrong predictions printed in the notebook. Typical causes: the sarcasm needs real-world knowledge, the headline is very short, or the vocabulary has rare or unknown words.

Limitations and future work
The data is news headlines, so the model may not work as well on casual social media text with slang and emojis.
Words outside the 10,000-word vocabulary are treated as unknown.
Possible improvements: Bidirectional LSTM, pre-trained embeddings (GloVe), tuning units/dropout/learning rate, or a Transformer model such as BERT.


                                                             **5. Coding**

How to run in Google Colab:
- Open the notebook in Colab (badge above, or upload the file).
- Set the runtime to GPU (optional, but faster): Runtime > Change runtime type > T4 GPU.
- Run all cells: Runtime > Run all.
- The data downloads automatically with kagglehub. If it fails, Colab will ask you to upload Sarcasm_Headlines_Dataset_v2.json manually from the Kaggle link.


References : 
Misra, R. and Arora, P. (2023). Sarcasm Detection using News Headlines Dataset. AI Open.
Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
Keras documentation: TextVectorization, Embedding, LSTM.
