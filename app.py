import streamlit as st
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import nltk

nltk.download("punkt")
nltk.download("stopwords")

# loading models 

clf = pickle.load(open("clf.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

# Cleaning Data 
import re , string

def cleanResume(text):

    cleantext = re.sub("https\S+\s"," ", text)
    cleantext = re.sub("RT|CC", " ", cleantext)
    cleantext = re.sub("#\S+\s", " ", cleantext)
    cleantext = re.sub("@\S+", " ", cleantext)
    cleantext = re.sub(r'[^x00-\x7f]', " ", cleantext)
    cleantext = re.sub('\s+', " ", cleantext)
    cleantext = re.sub(f'[{re.escape(string.punctuation)}]', " ", cleantext)

    return cleantext

# web app 

def app():
    st.title("Resume Screening App")

    upload_file = st.file_uploader("Upload Resume", type=["pdf", "docx","txt" ])

    if upload_file is not None:
        try:
            
            resume_bytes = upload_file.read()
            resume_text = resume_bytes.decode("utf-8")

        except UnicodeDecodeError:
            resume_text = resume_bytes.decode("latin-1")


        clean_resume = cleanResume(resume_text)
        input_fetures = tfidf.transform([clean_resume])
        prediction = clf.predict(input_fetures)[0]
        # print(prediction)

        st.write(prediction)

if __name__ == "__main__":
    app()