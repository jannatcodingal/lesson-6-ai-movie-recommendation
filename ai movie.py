import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
from colorama import init, Fore
import time
import sys
init(autoreset=True)
def load_data(file_path='imdb_top_1000.csv'):
    try:
        df=pd.read_csv(file_path)
        df['combined_features']=df['Genre'].fillna('')+''+df['Overview'].fillna('')
        return df
    except FileNotFoundError:
        print(Fore.RED + f"error: The File '{file_path}' was not found.")
        exit()
movies_df= load_data()
tfidf=TfidfVectorizer(stop_words='english')
tfidf_matrix=tfidf.fit_transform(movies_df['combined_features'])
cosine_sim=cosine_similarity(tfidf_matrix, tfidf_matrix)
def list_genres(df):
    return sorted(set(genre.strip() for sublist in df['Genre'].dropna().str.split(', ') for genre in sublist))
genres=list_genres(movies_df)
def recommend_movies(genre=None, mood=None, rating=None, top_n=5):
    filtered_df=movies_df
    if genre:
        filtered_df = filtered_df[filtered_df['Genre'].str.contains(genre, case=False, na=False)]
    if rating:
        filtered_df = filtered_df[filtered_df['IMDB_Rating'] >= rating]
    filtered_df=filtered_df.sample(frac=1).reset_index(drop=True)
    recommendations=[]
    for idx, row in filtered_df.iterrows():
        Overview=row['Overview']
        if pd.isna(Overview):
            continue
        polarity = TextBlob(Overview).sentiment.polarity
        if (mood and ((TextBlob(mood).sentiment.polarity<0 and polarity > 0) or polarity >= 0)) or not mood:
            recommendations.append((row['Series_Title'], polarity))
        if len(recommendations) == top_n:
            break
    return recommendations if recommendations else "No suitable movie recommendations found."
def display_recommendations(recs, name):
    print((Fore.YELLOW + f"Movie recommendations for {name}:"))
    for idx, (title, polarity) in enumerate(recs, 1):
        sentiment="positive" if polarity > 0 else "negative" if polarity < 0 else "neutral"
        print(f"{Fore.CYAN}{idx}. {title} (Polarity: {polarity:.2f}, {sentiment})")
def processing_animation():
    for _ in range(3):
        print(Fore.YELLOW + ".", end="", flush=True)
        time.sleep(0.5)
def handle_ai(name):
    print(Fore.BLUE + "\n Let's find some movie recommendations for you...")
    print(Fore.GREEN + "Available Genres: ", end="")
    for idx, genre in enumerate(genres, 1):
        print(f"{Fore.CYAN}{idx}. {genre}")
    print()
    while True:
        genre_input=input(Fore.YELLOW + "Enter Genre number or name: ").strip()
        if genre_input.isdigit() and  1 <= int(genre_input) <= len(genres):
                genre=genres[int(genre_input)-1]
                break
        elif genre_input.title() in genres:
            genre=genre_input.title()
            break
        print(Fore.RED + "Invalid input. Please try again.")
    mood= input(Fore.YELLOW + "Enter your mood: ").strip()
    print(Fore.BLUE + "\nAnalyzing mood", end="", flush=True)
    processing_animation()
    polarity=TextBlob(mood).sentiment.polarity
    mood_desc="Positive" if polarity > 0 else "Negative" if polarity < 0 else "Neutral"
    print(f"\n{Fore.GREEN}Mood detected: {mood_desc} (Polarity: {polarity:.2f}).\n")
    while True:
        rating_input=input(Fore.YELLOW + "Enter minimum IMDB rating (7.6-9.3) or 'skip': ").strip()
        if rating_input.lower() == 'skip':
            rating=None
            break
        try:
            rating=float(rating_input)
            if 7.6 <= rating <= 9.3:
                break
            print(Fore.RED + "Invalid rating. Please enter a rating between 7.6 and 9.3.")
        except ValueError:
            print(Fore.RED + "Invalid input. Please enter a valid number.")
    print(f"{Fore.BLUE}\nFinding suitable movie recommendations for {name}", end="", flush=True)
    processing_animation()
    recs=recommend_movies(genre=genre, mood=mood, rating=rating, top_n=5)
    if isinstance(recs, str):
        print(Fore.RED + recs + "\n")
    else:
        display_recommendations(recs, name)
    while True:
        action=input(Fore.YELLOW + "\nDo you want to find more recommendations? (yes/no): ").strip().lower()
        if action == "no":
            print(Fore.GREEN + "\nThank you for using the Movie Recommendation System!")
            break
        elif action=="yes":
            recs=recommend_movies(genre=genre, mood=mood, rating=rating, top_n=5)
            if isinstance(recs, str):
                print(Fore.RED + recs + "\n")
            else:
                display_recommendations(recs, name)
        else:
            print(Fore.RED + "Invalid choice. Please try again.")
def main():
    print(Fore.BLUE + "Welcome to the Movie Recommendation System!")
    name = input(Fore.YELLOW + "Enter your name: ").strip()
    print(f"\n{Fore.GREEN}Great to meet you, {name}! Let's get started.")
    handle_ai(name)
if __name__=="__main__":
    main()