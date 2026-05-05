🎬 Movie Recommender System (Hybrid AI-Based)

A smart **Movie Recommendation System** built using Python that combines:

- 🎭 Mood-based quiz input  
- 👥 Collaborative filtering (similar users)  
- 🎯 Content-based filtering (genres)  
- ⚖️ Hybrid recommendation strategy  

It suggests movies based on your **mood + users with similar taste + movie genres**.

Features

 Mood-Based Recommendations
Answer a simple quiz and get movie suggestions based on your emotional preference:

- Fast-paced vs emotional  
- Fantasy vs realistic  
- Preferred genre (Action, Romance, Comedy, Thriller)

 Collaborative Filtering
- Finds users with similar taste  
- Recommends movies liked by similar users  
- Uses cosine similarity / KNN approach  

 Content-Based Filtering
- Uses movie genres (Action, Drama, Comedy, etc.)  
- Converts genres into feature vectors  
- Matches movies with user preferences  

 Hybrid Recommendation System
Combines both approaches:

```python
final_score = (content_score * weight) + (collaborative_score * (1 - weight))
