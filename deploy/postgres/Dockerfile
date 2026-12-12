# PostgreSQL for the Azure test deployment (deploy.ps1), run as a container app.
# Data lives on the container disk only: it is lost if the container restarts (see README, "Data persistence").
FROM postgres:16
# runs once, when the data directory is first created: the "taxi" database comes from POSTGRES_DB
COPY init.sql /docker-entrypoint-initdb.d/
