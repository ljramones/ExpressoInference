#!/bin/sh
set -eu
bundle=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
base="$bundle/repository/org/dynamisengine/expresso-inference/0.2.0/expresso-inference-0.2.0"
mvn org.apache.maven.plugins:maven-install-plugin:3.1.4:install-file "-Dfile=$base.jar" "-DpomFile=$base.pom" \
  "-Dsources=$base-sources.jar" "$@"
