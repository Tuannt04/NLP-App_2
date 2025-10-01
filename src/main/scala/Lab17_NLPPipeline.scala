package com.harito.spark

import org.apache.spark.sql.SparkSession
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.feature.{HashingTF, IDF, RegexTokenizer, StopWordsRemover, Tokenizer}
import org.apache.spark.sql.functions._
import java.io.{File, PrintWriter}
import org.apache.spark.ml.linalg.SparseVector

object Lab17_NLPPipeline {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder
      .appName("NLP Pipeline Example")
      .master("local[*]")
      .getOrCreate()

    import spark.implicits._
    println("Spark Session created successfully.")
    println(s"Spark UI available at http://localhost:4040")
    println("Pausing for 10 seconds to allow you to open the Spark UI...")
    Thread.sleep(10000)

    // 1. --- Read Dataset ---
    val dataPath = "data/c4-train.00000-of-01024-30K.json.gz"
    val initialDF = spark.read.json(dataPath).limit(1000) // Limit for faster processing during lab
    println(s"Successfully read ${initialDF.count()} records.")
    initialDF.printSchema()
    println("\nSample of initial DataFrame:")
    initialDF.show(5, truncate = false)

    // --- Pipeline Stages Definition ---

    // 2. --- Tokenization ---
    val tokenizer = new RegexTokenizer()
      .setInputCol("text")
      .setOutputCol("tokens")
      .setPattern("\\s+|[.,;!?()\"']")

    // 3. --- Stop Words Removal ---
    val stopWordsRemover = new StopWordsRemover()
      .setInputCol(tokenizer.getOutputCol)
      .setOutputCol("filtered_tokens")

    // 4. --- Vectorization (Term Frequency) ---
    val hashingTF = new HashingTF()
      .setInputCol(stopWordsRemover.getOutputCol)
      .setOutputCol("raw_features")
      .setNumFeatures(20000)

    // 5. --- Vectorization (Inverse Document Frequency) ---
    val idf = new IDF()
      .setInputCol(hashingTF.getOutputCol)
      .setOutputCol("features")

    // 6. --- Assemble the Pipeline ---
    val pipeline = new Pipeline()
      .setStages(Array(tokenizer, stopWordsRemover, hashingTF, idf))

    // --- Time the main operations ---
    println("\nFitting the NLP pipeline...")
    val fitStartTime = System.nanoTime()
    val pipelineModel = pipeline.fit(initialDF)
    val fitDuration = (System.nanoTime() - fitStartTime) / 1e9d
    println(f"--> Pipeline fitting took $fitDuration%.2f seconds.")

    println("\nTransforming data with the fitted pipeline...")
    val transformStartTime = System.nanoTime()
    val transformedDF = pipelineModel.transform(initialDF)
    transformedDF.cache()
    val transformCount = transformedDF.count()
    val transformDuration = (System.nanoTime() - transformStartTime) / 1e9d
    println(f"--> Data transformation of $transformCount records took $transformDuration%.2f seconds.")

    // Calculate actual vocabulary size
    val actualVocabSize = transformedDF
      .select(explode($"filtered_tokens").as("word"))
      .filter(length($"word") > 1)
      .distinct()
      .count()
    println(s"--> Actual vocabulary size after tokenization and stop word removal: $actualVocabSize unique terms.")

    // --- Show and Save Results ---
    println("\nSample of transformed data:")
    transformedDF.select("text", "features").show(5, truncate = 50)

    val n_results = 20
    val results = transformedDF.select("text", "features").take(n_results)

    // Write metrics
    val log_path   = "log/lab17_metrics.log"
    new File(log_path).getParentFile.mkdirs()
    val logWriter = new PrintWriter(new File(log_path))
    try {
      logWriter.println("--- Performance Metrics ---")
      logWriter.println(f"Pipeline fitting duration: $fitDuration%.2f seconds")
      logWriter.println(f"Data transformation duration: $transformDuration%.2f seconds")
      logWriter.println(s"Actual vocabulary size (after preprocessing): $actualVocabSize unique terms")
      logWriter.println(s"HashingTF numFeatures set to: 20000")
    } finally {
      logWriter.close()
    }

    // Write results
    val result_path= "results/lab17_pipeline_output.txt"
    new File(result_path).getParentFile.mkdirs()
    val resultWriter = new PrintWriter(new File(result_path))
    try {
      resultWriter.println(s"--- NLP Pipeline Output (First $n_results results) ---")
      results.foreach { row =>
        val text = row.getAs[String]("text")
        val features = row.getAs[org.apache.spark.ml.linalg.Vector]("features")
        resultWriter.println("="*80)
        resultWriter.println(s"Original Text: ${text.substring(0, Math.min(text.length, 100))}...")
        resultWriter.println(s"TF-IDF Vector: ${features.toString}")
        resultWriter.println("="*80)
        resultWriter.println()
      }
    } finally {
      resultWriter.close()
    }

    // ======================
    // === EXERCISES PART ===
    // ======================

    // Exercise 1: Compare RegexTokenizer vs Tokenizer
    val simpleTokenizer = new Tokenizer()
      .setInputCol("text")
      .setOutputCol("simple_tokens")
    val simpleDF = simpleTokenizer.transform(initialDF)
    println("\n[Exercise 1] RegexTokenizer sample tokens:")
    transformedDF.select("tokens").show(5, truncate = false)
    println("[Exercise 1] Simple Tokenizer sample tokens:")
    simpleDF.select("simple_tokens").show(5, truncate = false)

    // Exercise 2: Try different numFeatures
    println("\n[Exercise 2] Trying different numFeatures values:")
    for (nf <- Array(10000, 20000, 50000)) {
      val hashingTF_var = new HashingTF()
        .setInputCol(stopWordsRemover.getOutputCol)
        .setOutputCol("raw_features")
        .setNumFeatures(nf)

      val idf_var = new IDF().setInputCol("raw_features").setOutputCol("features")
      val pipeline_var = new Pipeline().setStages(Array(tokenizer, stopWordsRemover, hashingTF_var, idf_var))
      val model_var = pipeline_var.fit(initialDF)
      val transformed_var = model_var.transform(initialDF)
      val vocabSize = transformed_var
        .select(explode($"filtered_tokens").as("word"))
        .distinct()
        .count()
      println(s"NumFeatures=$nf => Transformed count=${transformed_var.count()}, vocabSize=$vocabSize")
    }

    // Exercise 3: Count stopwords removed
    println("\n[Exercise 3] Stopword removal stats:")
    val stopwordStats = transformedDF
      .withColumn("tokens_count", size($"tokens"))
      .withColumn("filtered_count", size($"filtered_tokens"))
      .withColumn("removed", $"tokens_count" - $"filtered_count")
    stopwordStats.select("tokens_count","filtered_count","removed").show(10)

    // Exercise 4: Top-N TF-IDF terms (approx by weights)
    println("\n[Exercise 4] Top-N TF-IDF weights per document:")
    val topN = 5
    val topTerms = transformedDF.select("text", "features").map { row =>
      val text = row.getAs[String]("text")
      val features = row.getAs[SparseVector]("features")
      val topIndices = features.indices.zip(features.values)
        .sortBy(-_._2)
        .take(topN)
      (text.take(80), topIndices.mkString(", "))
    }
    topTerms.show(5, truncate=false)

    spark.stop()
    println("Spark Session stopped.")
  }
}
