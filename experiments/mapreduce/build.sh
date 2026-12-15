#!/usr/bin/env bash
# Build band-index.jar for E12 (the rewritten InvertedIndex).
#
# Hadoop 1.2.1 must be built/run with JDK 8, so the compile uses JDK 8 explicitly
# and leaves the system default JDK (17) alone -- the same arrangement the course
# setup script uses for the original Experiment 1.
#
#   ./build.sh                      # uses /usr/local/hadoop-1.2.1 and JDK 8
#   HADOOP_HOME=... JAVA8=... ./build.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HADOOP_HOME="${HADOOP_HOME:-/usr/local/hadoop-1.2.1}"
JAVA8="${JAVA8:-/usr/lib/jvm/java-8-openjdk-amd64}"

JAVAC="$JAVA8/bin/javac"
JAR="$JAVA8/bin/jar"
if [ ! -x "$JAVAC" ]; then
  echo "missing javac under $JAVA8 (Hadoop 1.2.1 needs JDK 8)" >&2
  exit 1
fi
if [ ! -f "$HADOOP_HOME/hadoop-core-1.2.1.jar" ]; then
  echo "missing $HADOOP_HOME/hadoop-core-1.2.1.jar" >&2
  exit 1
fi

CP="$HADOOP_HOME/hadoop-core-1.2.1.jar:$HADOOP_HOME/lib/commons-logging-1.1.1.jar"
CLASSES="$HERE/classes"
rm -rf "$CLASSES"
mkdir -p "$CLASSES"

"$JAVAC" -encoding UTF-8 -source 1.8 -target 1.8 -cp "$CP" -d "$CLASSES" \
  "$HERE"/src/com/example/bandindex/*.java

"$JAR" cf "$HERE/band-index.jar" -C "$CLASSES" .
echo "built $HERE/band-index.jar"
