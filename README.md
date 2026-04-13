# Video Recommendation System

A content-based video recommender system built using Python and Streamlit. This application suggests movies and TV shows based on the genre, cast, and description of a selected title.

## Overview

The Video Recommendation System uses Natural Language Processing (NLP) to analyze content features of movies and TV shows from the Netflix dataset. It implements a **TF-IDF (Term Frequency-Inverse Document Frequency)** Vectorizer to convert text data into numerical format and calculates the **Cosine Similarity** between titles to find the closest matches.

## Dataset
- Requires a `netflix_titles.csv` file (Kaggle Netflix dataset).
- The dataset must be placed in the root directory of this project.

## Features
- **Clean UI**: Minimalist user interface built with Streamlit.
- **Content-Based Filtering**: Recommends based on cast, genre (`listed_in`), and description.
- **Fast Processing**: Capable of handling thousands of rows efficiently by limiting the active dataset and using robust text vectorization.

## Algorithms & Libraries
- **Pandas**: Data manipulation and cleaning.
- **Scikit-learn (sklearn)**: 
  - `TfidfVectorizer` for text vectorization.
  - `cosine_similarity` for calculating the mathematical similarity between titles.
- **Streamlit**: Web application framework.

## Installation and Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/abhishelke1/Video-Recommendation-System.git
   cd Video-Recommendation-System
   ```

2. **Install the required packages:**
   ```bash
   pip install pandas scikit-learn streamlit
   ```

3. **Add the dataset:**
   Ensure `netflix_titles.csv` is in the same directory as the scripts.

4. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

## Academic Context
Developed for **Applied Data Science (PEIT313B)**.
