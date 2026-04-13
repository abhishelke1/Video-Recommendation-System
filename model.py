import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_data(filepath="netflix_titles.csv"):
    try:
        # Load the dataset
        df = pd.read_csv(filepath)
        
        # Drop rows where the title or description is missing to avoid errors
        df = df.dropna(subset=['title', 'description'])
        
        # Limit to 5000 rows to ensure fast processing and prevent memory crashes
        df = df.head(5000).reset_index(drop=True)
        
        # Fill any missing categorical data with empty strings
        df['listed_in'] = df['listed_in'].fillna('')
        df['cast'] = df['cast'].fillna('')
        
        # Create a unified 'content' feature for the vectorizer
        df['content'] = df['listed_in'] + " " + df['cast'] + " " + df['description']
        return df
    
    except FileNotFoundError:
        # Returns an empty dataframe if the CSV isn't found, preventing a hard crash
        return pd.DataFrame(columns=['title', 'content'])

def train_model(df):
    if df.empty:
        return None
        
    # Initialize TF-IDF Vectorizer
    tfidf = TfidfVectorizer(stop_words='english')
    
    # Create the TF-IDF matrix
    tfidf_matrix = tfidf.fit_transform(df['content'])
    
    # Calculate cosine similarity
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim

def get_recommendations(title, df, cosine_sim, top_n=5):
    if df.empty or cosine_sim is None:
        return ["Dataset not loaded properly. Please check netflix_titles.csv."]

    # Create a mapping of video titles to their index
    indices = pd.Series(df.index, index=df['title']).drop_duplicates()
    
    if title not in indices:
        return ["Video not found in database."]
        
    # Get the index of the selected video
    idx = indices[title]

    # Handle cases where multiple movies might have the exact same title
    if type(idx) is pd.Series:
        idx = idx.iloc[0]

    # Calculate similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort based on similarity scores (descending)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Extract the top N similar videos (excluding the video itself at index 0)
    sim_scores = sim_scores[1:top_n+1]
    video_indices = [i[0] for i in sim_scores]

    return df['title'].iloc[video_indices].tolist()

# Initialize data and model when the script loads
video_df = load_data()
similarity_matrix = train_model(video_df)