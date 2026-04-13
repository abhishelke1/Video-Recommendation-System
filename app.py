import streamlit as st
from model import video_df, similarity_matrix, get_recommendations

# Configure the page for a clean, minimalist layout
st.set_page_config(page_title="Video Recommender", layout="centered")

st.title("🎥 Content-Based Video Recommender")
st.write("Select a movie or TV show to find similar content based on genre, cast, and description.")

# Check if data loaded correctly before rendering the UI
if video_df.empty:
    st.error("⚠️ `netflix_titles.csv` not found. Please ensure the Kaggle dataset is in the same folder as this script.")
else:
    # Dropdown menu populated with titles from the dataset
    video_list = video_df['title'].values
    selected_video = st.selectbox("Choose a title you recently watched:", video_list)

    # Action trigger
    if st.button("Generate Recommendations"):
        with st.spinner("Analyzing content..."):
            recommendations = get_recommendations(selected_video, video_df, similarity_matrix)
            
            st.subheader("Recommended for you:")
            for i, video in enumerate(recommendations, 1):
                st.success(f"{i}. {video}")

st.markdown("---")
st.caption("Developed for Applied Data Science (PEIT313B)")