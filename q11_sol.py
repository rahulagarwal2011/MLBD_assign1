from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.sql.functions import udf
from pyspark.sql.types import DoubleType
import re

# -----------------------------------------
# Create Spark Session (No Logs)
# -----------------------------------------
spark = SparkSession.builder \
    .appName("Q11_Final") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# -----------------------------------------
# Load ONLY 2 Books
# -----------------------------------------
file_path = "file:///Users/rahul/Documents/Rahul Test/MLBD Assignment 1/data/gutenberg/{10.txt,200.txt}"

books_df = spark.sparkContext.wholeTextFiles(file_path) \
    .toDF(["file_name", "text"])

# -----------------------------------------
# Preprocessing
# -----------------------------------------

def clean_text(text):
    text = re.sub(r"\*\*\*.*?\*\*\*", "", text, flags=re.DOTALL)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return text

clean_udf = udf(clean_text)

books_df = books_df.withColumn("clean_text", clean_udf(col("text")))

# Tokenization
tokenizer = Tokenizer(inputCol="clean_text", outputCol="words")
words_df = tokenizer.transform(books_df)

# Stopword Removal
remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
filtered_df = remover.transform(words_df)

print("\nPreprocessing Completed")

rows = filtered_df.select("file_name", "filtered_words").collect()
for r in rows:
    print("\nFile:", r["file_name"])
    print("Sample Words:", r["filtered_words"][:20])

# -----------------------------------------
# TF Calculation
# -----------------------------------------
hashingTF = HashingTF(
    inputCol="filtered_words",
    outputCol="raw_features",
    numFeatures=5000
)

tf_df = hashingTF.transform(filtered_df)

print("\nTerm Frequency (TF)")
rows = tf_df.select("file_name", "raw_features").collect()

for r in rows:
    print("\nFile:", r["file_name"])
    print("TF Vector Size:", r["raw_features"].size)

# -----------------------------------------
# IDF + TF-IDF Calculation
# -----------------------------------------
idf = IDF(inputCol="raw_features", outputCol="features")
idf_model = idf.fit(tf_df)
tfidf_df = idf_model.transform(tf_df)

print("\nTF-IDF Computed")

rows = tfidf_df.select("file_name", "features").collect()

for r in rows:
    print("\nFile:", r["file_name"])
    print("TF-IDF Vector Size:", r["features"].size)

# -----------------------------------------
# Cosine Similarity
# -----------------------------------------

# Get vector for 10.txt
target_vector = tfidf_df.filter(
    col("file_name").contains("10.txt")
).select("features").first()[0]

def cosine_similarity(v):
    return float(v.dot(target_vector) / (v.norm(2) * target_vector.norm(2)))

cosine_udf = udf(cosine_similarity, DoubleType())

similarity_df = tfidf_df.withColumn(
    "similarity",
    cosine_udf(col("features"))
)

print("\nCosine Similarity Results")

results = similarity_df.select("file_name", "similarity").collect()

for r in results:
    print(r["file_name"], "->", round(r["similarity"], 4))

spark.stop()
