"""Local SQLite repository for public GEO matrices, preserving submitted values."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

from bioinsight.paths import data_root

DB_NAME = 'bioinsight.sqlite3'
MAX_SAVED_CELLS = 5_000_000
SCHEMA = '''
CREATE TABLE IF NOT EXISTS datasets (
 dataset_id INTEGER PRIMARY KEY, accession TEXT NOT NULL, filename TEXT NOT NULL,
 sha256 TEXT NOT NULL, saved_utc TEXT NOT NULL, provenance TEXT NOT NULL,
 n_samples INTEGER NOT NULL, n_features INTEGER NOT NULL,
 UNIQUE(accession, filename, sha256));
CREATE TABLE IF NOT EXISTS samples (
 dataset_id INTEGER NOT NULL REFERENCES datasets(dataset_id), sample_no INTEGER NOT NULL,
 sample_id TEXT NOT NULL, PRIMARY KEY(dataset_id, sample_no), UNIQUE(dataset_id, sample_id));
CREATE TABLE IF NOT EXISTS annotations (
 dataset_id INTEGER NOT NULL, sample_no INTEGER NOT NULL, field TEXT NOT NULL, value TEXT,
 PRIMARY KEY(dataset_id, sample_no, field),
 FOREIGN KEY(dataset_id, sample_no) REFERENCES samples(dataset_id, sample_no));
CREATE TABLE IF NOT EXISTS features (
 dataset_id INTEGER NOT NULL REFERENCES datasets(dataset_id), feature_no INTEGER NOT NULL,
 feature_id TEXT NOT NULL, PRIMARY KEY(dataset_id, feature_no));
CREATE TABLE IF NOT EXISTS measurements (
 dataset_id INTEGER NOT NULL, feature_no INTEGER NOT NULL, sample_no INTEGER NOT NULL, value REAL,
 PRIMARY KEY(dataset_id, feature_no, sample_no),
 FOREIGN KEY(dataset_id, feature_no) REFERENCES features(dataset_id, feature_no),
 FOREIGN KEY(dataset_id, sample_no) REFERENCES samples(dataset_id, sample_no)) WITHOUT ROWID;
'''


def database_path(path=None):
    return Path(path) if path is not None else data_root() / DB_NAME


def connect(path=None):
    path = database_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    conn.execute('PRAGMA foreign_keys = ON')
    conn.executescript(SCHEMA)
    return conn


def save_record(record, path=None):
    samples, expr, p = record['samples'], record['expression'], record['provenance']
    if list(samples.index) != list(expr.columns) or not samples.index.is_unique:
        raise ValueError('Sample IDs must be unique and aligned with the matrix.')
    if expr.size > MAX_SAVED_CELLS:
        raise ValueError('This local database prototype supports at most 5 million measurements per matrix. The explorer is still available for larger datasets.')
    if not len(samples) or not len(expr):
        raise ValueError('Empty matrix.')
    with closing(connect(path)) as conn, conn:
        # Serialize duplicate checks and inserts; a failed insert rolls back all rows.
        conn.execute('BEGIN IMMEDIATE')
        old = conn.execute('SELECT dataset_id FROM datasets WHERE accession=? AND filename=? AND sha256=?', (p['accession'], p['filename'], p['sha256_compressed_file'])).fetchone()
        if old:
            return old[0], False
        did = conn.execute('INSERT INTO datasets(accession, filename, sha256, saved_utc, provenance, n_samples, n_features) VALUES (?,?,?,?,?,?,?)', (p['accession'], p['filename'], p['sha256_compressed_file'], datetime.now(timezone.utc).isoformat(), json.dumps(p, ensure_ascii=False), len(samples), len(expr))).lastrowid
        conn.executemany('INSERT INTO samples VALUES (?,?,?)', ((did, i, str(s)) for i,s in enumerate(samples.index)))
        conn.executemany('INSERT INTO annotations VALUES (?,?,?,?)', ((did,i,str(field),None if pd.isna(value) else str(value)) for i,row in enumerate(samples.itertuples(index=False,name=None)) for field,value in zip(samples.columns,row)))
        conn.executemany('INSERT INTO features VALUES (?,?,?)', ((did,i,str(f)) for i,f in enumerate(expr.index)))
        # Stream tuples instead of materialising a second long-format dataframe.
        conn.executemany('INSERT INTO measurements VALUES (?,?,?,?)', ((did,i,j,None if pd.isna(value) else float(value)) for i,row in enumerate(expr.itertuples(index=False,name=None)) for j,value in enumerate(row)))
        return did, True

CATALOG = 'SELECT dataset_id, accession, filename, n_samples, n_features, saved_utc, sha256 FROM datasets ORDER BY dataset_id'
FIELDS = 'SELECT DISTINCT field FROM annotations WHERE dataset_id = ? ORDER BY field'
COUNTS = 'SELECT COUNT(*) AS measurements, COUNT(*) - COUNT(value) AS missing_measurements, COUNT(DISTINCT sample_no) AS samples, COUNT(DISTINCT feature_no) AS feature_rows FROM measurements WHERE dataset_id = ?'
GROUPS = 'SELECT value AS annotation, COUNT(*) AS samples FROM annotations WHERE dataset_id = ? AND field = ? GROUP BY value ORDER BY samples DESC, annotation'
FEATURE = '''SELECT f.feature_no, f.feature_id, s.sample_id, m.value
FROM features f JOIN measurements m USING (dataset_id, feature_no)
JOIN samples s USING (dataset_id, sample_no)
WHERE f.dataset_id = ? AND f.feature_id = ? ORDER BY f.feature_no, s.sample_no'''
PROVENANCE = 'SELECT provenance FROM datasets WHERE dataset_id = ?'


def query(sql, params=(), path=None):
    # Only fixed application-owned statements are accepted, not arbitrary SQL.
    if sql not in (CATALOG, FIELDS, COUNTS, GROUPS, FEATURE, PROVENANCE):
        raise ValueError('Use an approved query template.')
    with closing(connect(path)) as conn:
        return pd.read_sql_query(sql, conn, params=params)
