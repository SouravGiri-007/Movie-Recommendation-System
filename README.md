# 🎬 Movie Recommendation System

A small, beginner-friendly machine learning project that suggests movies you
might enjoy based on one movie you already like.

It uses **content-based filtering**: every movie is described by its genres,
keywords, tagline, cast, and director. Those descriptions are converted into
word-count vectors with **CountVectorizer**, and **cosine similarity** measures
how close two movies are. The closest movies are then printed as a ranked list.

---

## ✨ Features

- Recommends movies from a title you type in
- Content-based filtering (no user accounts, no rating history needed)
- Text features combined from genres, keywords, tagline, cast and director
- Similarity scored with cosine similarity
- Forgives small spelling mistakes and partial titles
- Simple command-line output, easy to read and extend
- Pure Python, no web framework or database

---

## 🛠 Technologies Used

- Python 3
- Pandas
- NumPy
- Scikit-learn (`CountVectorizer`, `cosine_similarity`)
- NLTK (`PorterStemmer` for lightweight text normalisation)

---

## 📂 Project Structure

```
movie recommendation/
├── app.py            # main script: loads data, builds the model, prints results
├── movies.csv        # movie dataset used for recommendations
├── requirements.txt  # Python dependencies
├── README.md
└── .gitignore
```

---

## 📊 Dataset

`movies.csv` contains 4,803 popular movies with the following columns:

| Column     | Description                                      |
|------------|--------------------------------------------------|
| `index`    | Row identifier from the original dataset         |
| `title`    | Movie title                                      |
| `genres`   | Genres, separated by spaces (e.g. `Action Crime`) |
| `keywords` | Story keywords (e.g. `superhero gotham city`)     |
| `tagline`  | Short marketing tagline                          |
| `cast`     | Main cast members, separated by spaces           |
| `director` | Director name                                    |
| `overview` | Short plot summary (not used by the model)       |

The data comes from the public **TMDB 5000 Movie Dataset** (originally collected
from [The Movie Database](https://www.themoviedb.org/)). The copy in this
repository is trimmed to the columns needed by the recommender.

---

## ⚙️ How It Works

1. Load `movies.csv` into a Pandas DataFrame.
2. Fill missing text values with empty strings.
3. Join `genres`, `keywords`, `tagline`, `cast` and `director` into one text
   blob per movie.
4. Lowercase the text and stem each word with NLTK's `PorterStemmer`, so words
   like `spaceship` and `spaceships` count as the same feature.
5. Feed the combined text to `CountVectorizer`, which counts word occurrences
   and ignores common English stop words.
6. Compute a movie-by-movie `cosine_similarity` matrix.
7. Take the movie title from the user, find the closest matching title with
   `difflib`, and print the 30 most similar movies.

Because the matrix is built from word counts, two movies score high when they
share genres, themes, cast and crew.

---

## 🚀 Installation

Clone or download the project, then install the dependencies:

```bash
pip install -r requirements.txt
```

Python 3.9 or newer is recommended.

NLTK's `PorterStemmer` is bundled with the library, so no extra corpus
download is needed.

---

## ▶️ Usage

Run the script from the project folder:

```bash
python app.py
```

Then type a movie name when prompted:

```
Loaded 4803 movies. Building the similarity matrix...
Ready.
Enter your favourite movie name: the dark knight
```

You can also pass the title directly and choose how many results to show:

```bash
python app.py "The Dark Knight" --top 10
```

Example output:

```
Closest match in the dataset: The Dark Knight

Movies suggested for you:

1. The Dark Knight Rises
2. Batman Begins
3. Kick-Ass
4. Kick-Ass 2
5. The Prestige
6. Batman Returns
7. The Killer Inside Me
8. Batman
9. Amidst the Devil's Wings
10. Batman & Robin
```

If the title is not found, the script says so instead of crashing. Partial
titles such as `dark knight` and small typos such as `avtar` still work.

---

## 🧪 Things to Try

- `python app.py "Interstellar"` — science fiction neighbours
- `python app.py "The Godfather"` — crime dramas
- `python app.py "Toy Story"` — animation and family movies
- `python app.py "avatar" --top 5` — shorter result list

---

## ⚠️ Limitations

- Recommendations depend entirely on the text features in the dataset; a poor
  or missing tagline/cast entry weakens the match.
- The model cannot learn from user behaviour or ratings.
- Movie titles are matched with a simple fuzzy search, not a full-text index.
- The correctness of recommendations is subjective — treat the list as a
  starting point, not a verdict.

---

## 🙏 Acknowledgements

- Dataset: **TMDB 5000 Movie Dataset**, derived from TMDB data and shared
  publicly on Kaggle. All movie metadata belongs to its original owners.
- This project was inspired by the classic beginner tutorial approach to
  content-based movie recommenders and by the public repository
  [`Nikhil-018/movies-recommendation-system`](https://github.com/Nikhil-018/movies-recommendation-system).
  The implementation here is written independently; it uses CountVectorizer
  (instead of TF-IDF), adds NLTK stemming, and fixes a few rough edges of the
  original script while keeping the same simple workflow.

---

## 📄 License

No license file is included yet. If you plan to publish this repository, add
the license you want to use (for example MIT) and keep the dataset
acknowledgements above.
