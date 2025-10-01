// Scala compiler version
ThisBuild / scalaVersion := "2.13.16"

// Đặt biến Spark version để dễ thay đổi
val sparkVersion = "3.5.1"

lazy val root = (project in file("."))
  .settings(
    name := "spark-nlp-labs",
    libraryDependencies ++= Seq(
      "org.apache.spark" %% "spark-core"  % sparkVersion,
      "org.apache.spark" %% "spark-sql"   % sparkVersion,
      "org.apache.spark" %% "spark-mllib" % sparkVersion
    )
  )

// Cho Spark quyền truy cập các package nội bộ trong Java 17+
Compile / run / fork := true
Compile / run / javaOptions ++= Seq(
  "--add-exports=java.base/sun.nio.ch=ALL-UNNAMED"
)
