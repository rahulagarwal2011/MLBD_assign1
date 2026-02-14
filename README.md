# 📘 CSL7110 -- Big Data Engineering Assignment

**Name:** Rahul Agarwal\ M25DE1040
**Course:** CSL7110 -- Machine Learning with Big Data\
**Tools Used:** Hadoop (MapReduce), Apache Spark (PySpark), Docker\
**Dataset:** Project Gutenberg Corpus

------------------------------------------------------------------------

#  Assignment Overview

This assignment covers:

-   Hadoop MapReduce (Q1--Q9)
-   Apache Spark DataFrame & MLlib (Q10--Q12)
-   Text Processing
-   TF-IDF & Cosine Similarity
-   Graph-like Network Construction

All implementations were executed locally using Docker (Hadoop cluster)
and Apache Spark.

------------------------------------------------------------------------

#  Part A -- Hadoop MapReduce (Q1--Q9)

## Q1 -- WordCount Map Phase

-   Input Type: LongWritable (byte offset)\
-   Value Type: Text (line)\
-   Output: (word, 1)

## Q2 -- Reduce Phase

Reducer aggregates word counts.

## Q3 -- Map Output

Each word is emitted as (word,1).

## Q4 -- Reducer Function

Sums values per key.

## Q5 -- Combiner

Reduces intermediate shuffle data.

## Q6 -- Driver Configuration

Defines Mapper, Reducer, key/value types, and I/O paths.

## Q7 -- Running on Docker Hadoop Cluster

Files copied to HDFS using:

    hadoop fs -copyFromLocal file.txt /user/iitj/

## Q8 -- Split Size Experiment

Parameter:

    mapreduce.input.fileinputformat.split.maxsize

Smaller split → more mappers\
Larger split → fewer mappers

## Q9 -- Performance Observation

Optimal split depends on file size and cluster capacity.

------------------------------------------------------------------------

# Part B -- Apache Spark (Q10--Q12)

## Q10 -- Metadata Extraction

Extracted: - Title - Release Date - Language - Encoding

Performed: - Books per year - Most common language - Average title
length

------------------------------------------------------------------------

## Q11 -- TF-IDF & Similarity

Preprocessing: - Removed headers - Lowercased text - Removed
punctuation - Tokenized words - Removed stopwords

TF measures frequency in document.\
IDF measures rarity across corpus.\
TF-IDF highlights important terms.

Cosine Similarity formula: Similarity = (A · B) / (\|\|A\|\| \|\|B\|\|)

Spark enables distributed similarity computation.

------------------------------------------------------------------------

## Q12 -- Author Influence Network

Extracted: - Author - Release Year

Defined influence if: 0 \< (yearB − yearA) ≤ 5

Computed: - In-degree - Out-degree - Top 5 influential authors

------------------------------------------------------------------------

#  Technologies Used

-   Hadoop 3.x
-   Docker
-   Apache Spark 4.x
-   PySpark MLlib
-   Java
-   Python

------------------------------------------------------------------------

#  Conclusion

This assignment demonstrates distributed processing with Hadoop,
scalable analytics with Spark, TF-IDF feature engineering, document
similarity computation, and graph-like network modeling in a big data
environment.
