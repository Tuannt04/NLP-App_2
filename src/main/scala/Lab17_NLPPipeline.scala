package com.harito.spark

import org.apache.spark.sql.SparkSession
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.feature.{HashingTF, IDF, RegexTokenizer, StopWordsRemover, Tokenizer, Normalizer}
import org.apache.spark.sql.functions._
import java.io.{File, PrintWriter}
import org.apache.spark.ml.linalg.{SparseVector, Vector}

object Lab17_NLPPipeline {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder
      .appName("NLP Pipeline Example")
      .master("local[*]")
      .getOrCreate()

    import spark.implicits._
    println("Spark Session created successfully.")
    println(s"Spark UI available at http://localhost:4040")

    // ======================
    // === Exercise 1-4 =====
    // ======================

    // 1. --- Read Dataset ---
    val limitDocuments = 1000
    val dataPath = "data/c4-train.00000-of-01024-30K.json.gz"

    val readStart = System.nanoTime()
    val initialDF = spark.read.json(dataPath).limit(limitDocuments)
    val readDuration = (System.nanoTime() - readStart) / 1e9d
    println(s"Successfully read ${initialDF.count()} records in $readDuration%.2f seconds.")
    initialDF.printSchema()
    println("\nSample of initial DataFrame:")
    initialDF.show(5, truncate = false)

    // --- Pipeline Stages Definition ---
    val tokenizer = new RegexTokenizer()
      .setInputCol("text")
      .setOutputCol("tokens")
      .setPattern("\\s+|[.,;!?()\"']")

    val stopWordsRemover = new StopWordsRemover()
      .setInputCol(tokenizer.getOutputCol)
      .setOutputCol("filtered_tokens")

    val hashingTF = new HashingTF()
      .setInputCol(stopWordsRemover.getOutputCol)
      .setOutputCol("raw_features")
      .setNumFeatures(20000)

    val idf = new IDF()
      .setInputCol(hashingTF.getOutputCol)
      .setOutputCol("features")

    val pipeline = new Pipeline()
      .setStages(Array(tokenizer, stopWordsRemover, hashingTF, idf))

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

    val actualVocabSize = transformedDF
      .select(explode($"filtered_tokens").as("word"))
      .filter(length($"word") > 1)
      .distinct()
      .count()
    println(s"--> Actual vocabulary size after tokenization and stop word removal: $actualVocabSize unique terms.")

    println("\nSample of transformed data:")
    transformedDF.select("text", "features").show(5, truncate = 50)

    val n_results = 20
    val results = transformedDF.select("text", "features").take(n_results)

    val log_path   = "log/lab17_metrics.log"
    new File(log_path).getParentFile.mkdirs()
    val logWriter = new PrintWriter(new File(log_path))
    try {
      logWriter.println("--- Performance Metrics ---")
      logWriter.println(f"Data read duration: $readDuration%.2f seconds")
      logWriter.println(f"Pipeline fitting duration: $fitDuration%.2f seconds")
      logWriter.println(f"Data transformation duration: $transformDuration%.2f seconds")
      logWriter.println(s"Actual vocabulary size (after preprocessing): $actualVocabSize unique terms")
      logWriter.println(s"HashingTF numFeatures set to: 20000")
    } finally {
      logWriter.close()
    }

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

    // ======================
    // === Exercise Update ==
    // ======================

    // 1. Normalizer
    val normalizer = new Normalizer()
      .setInputCol("features")
      .setOutputCol("norm_features")

    val normStart = System.nanoTime()
    val normDF = normalizer.transform(transformedDF).cache()
    val normDuration = (System.nanoTime() - normStart) / 1e9d
    println(f"--> Normalization took $normDuration%.2f seconds.")

        // 2. Similarity search (cosine similarity)
    println("\n[Exercise Update] Finding top-K similar documents:")
    val sampleDoc = normDF.limit(1).collect()(0)
    val sampleVector = sampleDoc.getAs[Vector]("norm_features")
    val bcSample = spark.sparkContext.broadcast(sampleVector)

    def cosineSimilarity(v1: Vector, v2: Vector): Double = {
      val arr1 = v1.toArray
      val arr2 = v2.toArray
      val dot = arr1.zip(arr2).map { case (a, b) => a * b }.sum
      val norm1 = math.sqrt(arr1.map(x => x * x).sum)
      val norm2 = math.sqrt(arr2.map(x => x * x).sum)
      if (norm1 == 0.0 || norm2 == 0.0) 0.0 else dot / (norm1 * norm2)
    }

    val sims = normDF.select("text", "norm_features").map { row =>
      val text = row.getAs[String]("text")
      val vec = row.getAs[Vector]("norm_features")
      val sim = cosineSimilarity(bcSample.value, vec)
      (text.take(80), sim)
    }
    val topK = sims.orderBy(desc("_2")).take(5)
    println("Top-5 similar documents:")
    topK.foreach { case (txt, sim) => println(f"Sim=$sim%.4f | Text: $txt") }

    // Append Top-K results to the same output file
    import java.io.FileOutputStream
    val resultWriter2 = new PrintWriter(new FileOutputStream(new File(result_path), true))
    try {
      resultWriter2.println()
      resultWriter2.println("--- Top-K Similar Documents ---")
      topK.foreach { case (txt, sim) =>
        resultWriter2.println(f"Sim=$sim%.4f | Text: $txt")
      }
    } finally {
      resultWriter2.close()
    }

    spark.stop()
    println("Spark Session stopped.")
  }
}
