#%%
import pandas as pd
import os
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk import word_tokenize
#%%


def load_data():
    """Loading data into Dataframe"""
    try:
        df = pd.read_csv(r"C:\Users\Pardhu\DS ML Projects\SMS_Email Spam Classification\spam.csv",
                     encoding="latin-1")
        return df
    except Exception as e:
        print('Unexpected Error: %s', e)

def preprocessing_data(df):
    """Pre-processing the data"""
    ## droping columns 
    df = df.drop(['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], axis=1)
    ## renaming columns
    df = df.rename(columns={'v1':'target','v2':'text'})
    ## Label Encoding
    le = LabelEncoder()
    df['target'] = le.fit_transform(df['target'])
    ## Drop Duplicate Values
    df = df.drop_duplicates(subset ='text',keep ='first')
    return df

def get_pos(tag):
    """Converting text into numbers"""
    """Lowercase->Tokenize->Remove all non-alphabets->
    remove all stopwords->stemming"""
    ## Getting the "Parts of Speech" of the word
    if tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def text_lemmantization(text):
    lemma = WordNetLemmatizer()
    stopword = set(stopwords.words('english'))
    if not isinstance(text,str):
        return ""
    else:
        ## Lowercase and Tokenize :
        tokens = nltk.word_tokenize(text.lower())
        ## Remove all non-alphabets :
        words = [item for item in tokens if item.isalnum()]
        ## Remove all stopwords :
        clean_text = [item for item in words if item not in stopword]
        # Parts of Speech tagging :
        tagged = pos_tag(clean_text)
        ## Lemmantization :
        lemma_text = [lemma.lemmatize(word,pos=get_pos(tag)) for word,tag in tagged]

        return " ".join(lemma_text)
    
def spam_corpus(df):
    """Understand the spam words which are commonly repeated"""
    spam = []
    for word in df[df['target'] == 1]['text'].to_list():
        for item in word.split():
            spam.append(item)
    from collections import Counter
    return Counter(spam)

def save_data(df,spam):
    """Saving Datasets"""
    data_path = os.path.join('interim_data')
    os.makedirs(data_path,exist_ok=True)
    ## DataFrame(Lemmantized):
    df.to_csv(os.path.join(data_path,'df_lemma.csv'),index=False)
    ## Spam Words Frequency:
    df_spam = pd.DataFrame(spam.items(), columns=["words", "count"])
    df_spam.to_csv(os.path.join(data_path,"spam_counts.csv"),index=False)



## Loading Data
df = load_data()

## Preprocessing Data
df_preprocessed = preprocessing_data(df)

## Lemmantization Data
df_preprocessed['text'] = df_preprocessed['text'].apply(text_lemmantization)
df_lemma = df_preprocessed ## Because the df_preprocessed is Lemmantized

## Finding Spam Frequency
spam_words_freq = spam_corpus(df_lemma)

## Saving Data
save_data(df_lemma,spam_words_freq)


