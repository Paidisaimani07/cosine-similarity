import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Load dataset
movies = pd.read_csv("tmdb_5000_movies.csv")

# Step 2: Keep required columns
movies = movies[['title', 'overview']]
movies = movies.dropna()

# make titles lowercase
movies['title'] = movies['title'].str.lower()

# Step 3: Convert text to vectors
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(movies['overview'])

# Step 4: Compute cosine similarity
similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)


# Step 5: Recommendation function
def recommend(movie_name):

    movie_name = movie_name.lower()

    if movie_name not in movies['title'].values:
        print("❌ Movie not found in dataset.")
        return []

    index = movies[movies['title'] == movie_name].index[0]

    similarity_scores = list(enumerate(similarity_matrix[index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    top_movies = similarity_scores[1:6]

    recommendations = []

    for movie in top_movies:
        recommendations.append(movies.iloc[movie[0]].title.title())

    return recommendations


# Step 6: User input
movie_input = input("Enter a movie name: ")

recommended_movies = recommend(movie_input)

if len(recommended_movies) == 0:
    exit()

print("\n🎬 Recommended Movies:")

for m in recommended_movies:
    print("👉", m)