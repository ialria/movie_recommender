
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load your datasets
movies = pd.read_csv('data/movies.csv')
ratings = pd.read_csv('data/ratings.csv')

# Prepare genre dummy variables for movies
genre_dummies = movies['genres'].str.get_dummies('|')
movies = pd.concat([movies, genre_dummies], axis=1)

# --- Mood Quiz (your improved version) ---
def mood_quiz():
    print("🎉 Let's find a movie that matches your mood! 🎉")
    
    print("\nQ1. Do you want something fast-paced or slow and emotional?")
    print("1. Fast-paced")
    print("2. Slow and emotional")
    q1 = input("Your choice (1 or 2): ").strip()
    
    print("\nQ2. Do you prefer a fantasy world or a realistic setting?")
    print("1. Fantasy world")
    print("2. Realistic setting")
    q2 = input("Your choice (1 or 2): ").strip()
    
    print("\nQ3. More action, romance, comedy or thriller?")
    print("1. Action")
    print("2. Romance")
    print("3. Comedy")
    print("4. Thriller")
    q3 = input("Your choice (1, 2, 3 or 4): ").strip()

    genres = set()
    
    # Map Q1
    if q1 == '1':
        genres.add('Action')
    else:
        genres.add('Drama')
    
    # Map Q2
    if q2 == '1':
        genres.add('Fantasy')
    else:
        genres.add('Drama')
    
    # Map Q3
    if q3 == '1':
        genres.add('Action')
    elif q3 == '2':
        genres.add('Romance')
    elif q3 == '3':
        genres.add('Comedy')
    elif q3 == '4':
        genres.add('Thriller')
    else:
        genres.add('Drama')  # default fallback
    
    print(f"\nGot it! You're into: {', '.join(genres)}. Finding similar users and recommending movies...\n")
    return genres

# --- Build user profiles based on average genre ratings ---
def build_user_profiles(ratings, movies, genre_columns):
    # Merge ratings with movie genres
    merged = ratings.merge(movies[['movieId'] + genre_columns], on='movieId')
    # Multiply user rating with genre flag to get weighted preferences
    for genre in genre_columns:
        merged[genre] = merged[genre] * merged['rating']
    # Aggregate average rating per genre for each user
    user_profiles = merged.groupby('userId')[genre_columns].mean()
    return user_profiles.fillna(0)

# --- Create a "mood profile" vector from genres ---
def create_mood_profile(genres, genre_columns):
    profile = np.zeros(len(genre_columns))
    for i, genre in enumerate(genre_columns):
        if genre in genres:
            profile[i] = 1
    return profile.reshape(1, -1)

# --- Find the most similar user(s) to mood profile ---
def find_similar_users(mood_profile, user_profiles, top_n=1):
    similarities = cosine_similarity(mood_profile, user_profiles)[0]
    top_users = np.argsort(similarities)[::-1][:top_n]  # indices of top users
    user_ids = user_profiles.index[top_users].tolist()
    return user_ids

# --- Get collaborative recommendations for similar user(s) ---
def get_collaborative_recommendations(user_id, ratings, k=10):
    # Simple user-based collaborative filtering example:
    # Recommend top k movies rated highly by this user but not watched by the mood user
    
    user_ratings = ratings[ratings['userId'] == user_id]
    top_movies = user_ratings.sort_values('rating', ascending=False)['movieId'].unique()[:k]
    return top_movies.tolist()

# --- Main program ---
if __name__ == "__main__":
    # Define genres list (columns from genre dummies)
    genre_columns = genre_dummies.columns.tolist()
    
    # 1. Get mood genres
    user_genres = mood_quiz()
    
    # 2. Build user profiles from ratings and movie genres
    user_profiles = build_user_profiles(ratings, movies, genre_columns)
    
    # 3. Create mood profile vector
    mood_profile_vec = create_mood_profile(user_genres, genre_columns)
    


    # 4. Find most similar user(s)
    similar_users = find_similar_users(mood_profile_vec, user_profiles, top_n=1)
    similar_user_id = similar_users[0]
    print(f"Found user {similar_user_id} with similar taste!")
    
    # 5. Get collaborative recommendations for that user
    recommendations = get_collaborative_recommendations(similar_user_id, ratings, k=10)
    
    # 6. Show recommended movies titles
    recommended_movies = movies[movies['movieId'].isin(recommendations)]
    print("\n🎬 Recommended Movies based on similar user:")
    for idx, row in recommended_movies.iterrows():
        print(f"- {row['title']}")
