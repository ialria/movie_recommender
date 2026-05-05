import pandas as pd

def get_hybrid_recommendations(content_scores, collaborative_scores, weight=0.5):
    final_scores = {}

    for movie_id in set(content_scores.keys()).union(collaborative_scores.keys()):
        content_score = content_scores.get(movie_id, 0)
        collab_score = collaborative_scores.get(movie_id, 0)
        final_score = weight * content_score + (1 - weight) * collab_score
        final_scores[movie_id] = final_score

    sorted_movies = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
    return [movie_id for movie_id, _ in sorted_movies]
