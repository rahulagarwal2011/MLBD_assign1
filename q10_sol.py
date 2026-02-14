from pyspark.sql import SparkSession, Row
from pyspark.sql.functions import regexp_extract, col, avg, length
from pyspark.sql.functions import input_file_name

# ---------------------------------
# Create Spark Session (No Logs)
# ---------------------------------
spark = SparkSession.builder.appName("Q10_Metadata").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# ---------------------------------
# Load All Gutenberg Books
# ---------------------------------
path = "file:///Users/rahul/Documents/Rahul Test/MLBD Assignment 1/data/gutenberg"

rdd = spark.sparkContext.wholeTextFiles(path)

books_df = rdd.map(lambda x: Row(file_name=x[0], text=x[1])).toDF()

# ---------------------------------
# Extract Metadata using Regex
# ---------------------------------
books_df = books_df \
    .withColumn("title",
        regexp_extract("text", r"Title:\s*([^\n\r]*)", 1)) \
    .withColumn("release_date",
        regexp_extract("text", r"Release Date:.*?(\d{4})", 1)) \
    .withColumn("language",
        regexp_extract("text", r"Language:\s*([^\n\r]*)", 1)) \
    .withColumn("encoding",
        regexp_extract("text", r"Character set encoding:\s*([^\n\r]*)", 1))

# ---------------------------------
# Remove Empty Metadata Rows
# ---------------------------------
books_df = books_df.filter(col("title") != "")

# ---------------------------------
# 1. Books Released Per Year
# ---------------------------------
print("\nBooks Released Per Year:")
books_df.groupBy("release_date") \
    .count() \
    .orderBy("release_date") \
    .show()

# ---------------------------------
# 2. Most Common Language
# ---------------------------------
print("\nMost Common Language:")
books_df.groupBy("language") \
    .count() \
    .orderBy(col("count").desc()) \
    .show(1)

# ---------------------------------
# 3. Average Title Length
# ---------------------------------
print("\nAverage Title Length:")
books_df.select(avg(length("title")).alias("avg_title_length")).show()

spark.stop()
