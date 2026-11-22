from pathlib import Path

#1.Пути
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data"
CACHE_DIR = BASE_DIR / "cache"
FIG_DIR = BASE_DIR / "figures"

for folder in (DATA_DIR, CACHE_DIR, FIG_DIR):
    folder.mkdir(parents=True, exist_ok=True)

#2. Исходные файлы датасета
MOVIES_FEATURES = DATA_DIR / "processed_movies.csv"  
MOVIES_META = DATA_DIR / "movies_metadata.csv"        
RATINGS = DATA_DIR / "ratings.csv"                  
LINKS = DATA_DIR / "links.csv"                       
KEYWORDS = DATA_DIR / "keywords.csv"                  
CREDITS = DATA_DIR / "credits.csv"                    

# 3.Производные файлы
RATINGS_FILTERED = DATA_DIR / "ratings_filtered.csv"
BRIDGE_FILE = CACHE_DIR / "bridge.csv"
MOVIES_INDEX = CACHE_DIR / "movies_index.csv"
MOVIE_KEYWORDS = CACHE_DIR / "movie_keywords.csv"
MOVIE_PEOPLE = CACHE_DIR / "movie_people.csv"


# 5.Воспроизводимость
RANDOM_STATE = 42

# 6. Пороги фильтрации оценок
MIN_MOVIE_RATINGS = 50
MIN_USER_RATINGS = 20
TOP_USERS = 10000
CHUNK_SIZE = 2_000_000
CREDITS_CHUNK_SIZE = 4000

# 7. Доли гибрида (сумма = 1.0)
WEIGHT_CONTENT = 0.25     
WEIGHT_PLOT = 0.20         
WEIGHT_KEYWORDS = 0.15     
WEIGHT_CREDITS = 0.10     
WEIGHT_NCF = 0.20          
WEIGHT_FUZZY = 0.10        

# 8. Параметры текстовых сигналов
TFIDF_MAX_FEATURES_PLOT = 20000
TFIDF_MAX_DF_PLOT = 0.5
TFIDF_MIN_DF_PLOT = 2

TFIDF_MAX_FEATURES_KEYWORDS = 5000
TFIDF_MIN_DF_KEYWORDS = 1

TOP_ACTORS = 5000
TOP_DIRECTORS = 5000
TOP_KEYWORDS = 8000

# 9. Параметры моделей
N_SVD_COMPONENTS = [2, 5, 10, 20, 50]
NCF_EMBEDDING_DIM = 32
NCF_HIDDEN = [128, 64]
NCF_EPOCHS = 10
NCF_BATCH_SIZE = 1024
NCF_LR = 0.001
NCF_NEGATIVES = 4
NCF_MAX_PAIRS = 2_000_000
POSITIVE_RATING = 4.0

N_KMEANS_CLUSTERS = 6
SHAP_SAMPLE_SIZE = 200

# 10. Интерфейс 
TOP_N_RECOMMENDATIONS = 10
TOP_N_SIMILAR = 20
