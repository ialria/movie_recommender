import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
ratings = pd.read_csv("data/ratings.csv")
user_item_matrix = ratings.pivot_table(index='userId', columns='movieId', values='rating').fillna(0)
model_knn = NearestNeighbors(metric='cosine', algorithm='brute')
model_knn.fit(user_item_matrix)
def get_collaborative_recommendations(user_id, k=5):
     if user_id not in user_item_matrix.index:
        return []
     distances, indices = model_knn.kneighbors([user_item_matrix.loc[user_id]], n_neighbors=k+1)
     similar_users = indices.flatten()[1:] 
     avg_ratings = user_item_matrix.iloc[similar_users].mean().sort_values(ascending=False)

     rated_movies = user_item_matrix.loc[user_id][user_item_matrix.loc[user_id] > 0].index
     recommendations = avg_ratings.drop(rated_movies).head(k)

     return list(recommendations.index)





                                    