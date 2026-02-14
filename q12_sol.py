from pyspark.sql import SparkSession
from pyspark.sql.functions import regexp_extract, col
from pyspark.sql.functions import count
from pyspark.sql.types import IntegerType
from pyspark.sql.functions import when

# ----------------------------------------
# Spark Session (Clean Output)
# ----------------------------------------
spark = SparkSession.builder \
    .appName("Q12_Author_Influence_Network") \
    .master("local[*]") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# ----------------------------------------
# Load Gutenberg Dataset (Whole Files)
# ----------------------------------------
file_path = "file:///Users/rahul/Documents/Rahul Test/MLBD Assignment 1/data/gutenberg/*.txt"

rdd = spark.sparkContext.wholeTextFiles(file_path)

books_df = rdd.toDF(["file_name", "text"])

# ----------------------------------------
# Extract Author and Release Year
# ----------------------------------------
books_df = books_df \
    .withColumn("author",
        regexp_extract("text", r"Author:\s*([^\n\r]*)", 1)
    ) \
    .withColumn("release_year",
        regexp_extract("text", r"Release Date:.*?(\d{4})", 1)
    )

# Keep only valid 4-digit years
books_df = books_df.withColumn(
    "release_year",
    when(col("release_year").rlike("^[0-9]{4}$"),
         col("release_year").cast(IntegerType())
    ).otherwise(None)
)

# Remove null authors and null years
books_df = books_df.filter(
    (col("author") != "") &
    (col("release_year").isNotNull())
)

print("\n-----------------------------")
print("Sample Extracted Metadata")
print("-----------------------------")
books_df.select("author", "release_year").show(5, truncate=False)

# ----------------------------------------
# Part 2 – Influence Network Construction
# ----------------------------------------

X = 5   # Time window (years)

# Self join
df1 = books_df.alias("a")
df2 = books_df.alias("b")

influence_df = df1.join(
    df2,
    (col("a.author") != col("b.author")) &
    (col("b.release_year") >= col("a.release_year")) &
    (col("b.release_year") <= col("a.release_year") + X)
).select(
    col("a.author").alias("author1"),
    col("b.author").alias("author2")
).distinct()

print("\n-----------------------------")
print("Sample Influence Edges")
print("-----------------------------")
influence_df.show(5, truncate=False)

# ----------------------------------------
# Part 3 – Degree Analysis
# ----------------------------------------

# Out-degree (author1 influences others)
out_degree = influence_df.groupBy("author1") \
    .agg(count("*").alias("out_degree")) \
    .orderBy(col("out_degree").desc())

# In-degree (author2 influenced by others)
in_degree = influence_df.groupBy("author2") \
    .agg(count("*").alias("in_degree")) \
    .orderBy(col("in_degree").desc())

print("\n-----------------------------")
print("Top 5 Authors by Out-Degree")
print("-----------------------------")
out_degree.show(5, truncate=False)

print("\n-----------------------------")
print("Top 5 Authors by In-Degree")
print("-----------------------------")
in_degree.show(5, truncate=False)

spark.stop()
