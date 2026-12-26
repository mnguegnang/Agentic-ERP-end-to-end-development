#!/bin/bash
# Creates the MLflow tracking database and role (MLflow blueprint WP1).
# Runs from /docker-entrypoint-initdb.d on an EMPTY pg_data volume only.
# For an existing volume, run the same statements by hand.
set -euo pipefail
: "${MLFLOW_DB_PASSWORD:?MLFLOW_DB_PASSWORD must be set to create the mlflow database}"
psql -v ON_ERROR_STOP=1 -v pw="$MLFLOW_DB_PASSWORD" \
     --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-'SQL'
	CREATE ROLE mlflow LOGIN PASSWORD :'pw';
	CREATE DATABASE mlflow OWNER mlflow;
SQL
