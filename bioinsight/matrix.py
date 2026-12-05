"""Read GEO Series Matrix files without altering expression measurements."""
import csv
import gzip
import hashlib
import io
import re
from datetime import datetime, timezone
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import requests

from bioinsight.geo import validate_accession, fetch_series

MAX_COMPRESSED = 100 * 1024**2
MAX_EXPANDED = 350 * 1024**2
MAX_CELLS = 50_000_000
MISSING = ['', 'NA', 'NaN', 'nan', 'N/A', 'null', 'NULL']


def matrix_directory(accession):
    accession = validate_accession(accession)
    return f'https://ftp.ncbi.nlm.nih.gov/geo/series/{accession[:-3] if len(accession)>6 else "GSE"}nnn/{accession}/matrix/'


def valid_filename(accession, filename):
    return bool(re.fullmatch(rf'{re.escape(validate_accession(accession))}(?:-GPL[1-9][0-9]*)?_series_matrix\.txt\.gz', filename))


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.links.extend(v for k, v in attrs if k == 'href' and v)


def list_matrices(accession):
    accession = validate_accession(accession)
    response = requests.get(matrix_directory(accession), timeout=(10, 30))
    response.raise_for_status()
    links = _Links()
    links.feed(response.text)
    return sorted({name for name in links.links if valid_filename(accession, name)})


def discover_matrices(accession):
    """Prefer a real directory listing; otherwise return explicitly unverified candidates."""
    accession = validate_accession(accession)
    try:
        files = list_matrices(accession)
        if files:
            return files, None
        reason = 'Directory returned no supported filenames.'
    except requests.RequestException as exc:
        reason = f'Directory unavailable: {exc}'
    platforms = []
    try:
        platforms = sorted({p for p in fetch_series(accession)['fields'].get('platform_id', [])
                            if re.fullmatch(r'GPL[1-9][0-9]*', p)})
    except (requests.RequestException, ValueError) as exc:
        reason += f'; study metadata unavailable: {exc}'
    # These follow GEO naming conventions, but existence is not established until download.
    files = [f'{accession}_series_matrix.txt.gz']
    files += [f'{accession}-{p}_series_matrix.txt.gz' for p in platforms]
    return files, reason


def _download(url):
    with requests.get(url, stream=True, timeout=(10, 90)) as response:
        response.raise_for_status()
        buf = io.BytesIO()
        for chunk in response.iter_content(1024 * 1024):
            if buf.tell() + len(chunk) > MAX_COMPRESSED:
                raise ValueError('Compressed file exceeds the 100 MiB safety limit.')
            buf.write(chunk)
        return buf.getvalue()


def parse_matrix(raw, accession):
    accession = validate_accession(accession)
    if len(raw) > MAX_COMPRESSED:
        raise ValueError('Compressed file exceeds safety limit.')
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
        text = gz.read(MAX_EXPANDED + 1)
    if len(text) > MAX_EXPANDED:
        raise ValueError('Expanded file exceeds the 350 MiB safety limit.')
    stream = io.StringIO(text.decode('utf-8-sig'))
    del text
    metadata, series = {}, {}
    for line in stream:
        if line.strip() == '!series_matrix_table_begin':
            break
        if not line.startswith(('!Sample_', '!Series_')):
            continue
        key, *values = next(csv.reader([line], delimiter='\t'))
        target = metadata if key.startswith('!Sample_') else series
        key = key.split('_', 1)[1]
        target.setdefault(key, []).append(values)
    else:
        raise ValueError('No Series Matrix table found.')
    series_ids = [v for row in series.get('geo_accession', []) for v in row]
    if series_ids != [accession]:
        raise ValueError('Series accession does not match the requested study.')
    ids_rows = metadata.get('geo_accession', [])
    if len(ids_rows) != 1:
        raise ValueError('Expected one sample accession row.')
    ids = ids_rows[0]
    if not ids or len(set(ids)) != len(ids) or any(not re.fullmatch(r'GSM[1-9][0-9]*', x) for x in ids):
        raise ValueError('Missing, invalid or duplicate sample accessions.')
    cols = {}
    for key, rows in metadata.items():
        if key == 'geo_accession':
            continue
        for n, row in enumerate(rows, 1):
            if len(row) != len(ids):
                raise ValueError(f'Metadata row {key} does not match sample count.')
            name = f'{key} [{n}]' if len(rows) > 1 else key
            cols[name] = row
    samples = pd.DataFrame(cols, index=pd.Index(ids, name='sample_id'))
    header = next(csv.reader([stream.readline()], delimiter='\t'))
    if not header or header[0] != 'ID_REF' or len(set(header[1:])) != len(header[1:]) or set(header[1:]) != set(ids):
        raise ValueError('Expression table sample identifiers do not match metadata.')
    # Inspect the data block before pandas can silently pad short rows.
    table = io.StringIO()
    table.write('\t'.join(header) + '\n')
    feature_count = 0
    for line in stream:
        if line.strip() == '!series_matrix_table_end':
            break
        if line.count('\t') != len(ids):
            raise ValueError('Expression row has an unexpected number of fields.')
        feature_count += 1
        if feature_count * len(ids) > MAX_CELLS:
            raise ValueError('Expression matrix exceeds the 50 million cell safety limit.')
        table.write(line)
    else:
        raise ValueError('Expression table end marker is missing.')
    if not feature_count:
        raise ValueError('No expression measurements in this Series Matrix.')
    table.seek(0)
    expression = pd.read_csv(table, sep='\t', dtype={**{i: 'float64' for i in header[1:]}, 'ID_REF': str}, keep_default_na=False, na_values={i: MISSING for i in header[1:]})
    if expression['ID_REF'].isna().any() or expression['ID_REF'].str.strip().eq('').any():
        raise ValueError('Expression table contains empty feature identifiers.')
    expression = expression.set_index('ID_REF').loc[:, ids]
    expression.index.name = 'feature_id'
    if np.isinf(expression.to_numpy()).any():
        raise ValueError('Expression matrix contains infinite values.')
    return samples, expression


def fetch_matrix(accession, filename):
    accession = validate_accession(accession)
    if not valid_filename(accession, filename):
        raise ValueError('Invalid GEO Series Matrix filename.')
    url = matrix_directory(accession) + filename
    raw = _download(url)
    return matrix_record(raw, accession, filename, source_url=url)


def matrix_record(raw, accession, filename, source_url=None):
    accession = validate_accession(accession)
    if not valid_filename(accession, filename):
        raise ValueError('Invalid GEO Series Matrix filename. Keep the original .txt.gz name.')
    samples, expression = parse_matrix(raw, accession)
    return {'samples': samples, 'expression': expression, 'provenance': {
        'accession': accession, 'filename': filename, 'source_url': source_url,
        'ingestion_method': 'direct_download' if source_url else 'local_upload',
        'retrieved_utc': datetime.now(timezone.utc).isoformat(),
        'sha256_compressed_file': hashlib.sha256(raw).hexdigest(),
        'compressed_bytes': len(raw), 'processing': 'Parsed submitted Series Matrix; no normalisation, imputation, feature selection or exclusions.'}}


def audit_matrix(expression):
    missing = expression.isna()
    per_sample = pd.DataFrame({'sample_id': expression.columns, 'missing_values': missing.sum().to_numpy(), 'missing_percent': (missing.mean()*100).to_numpy(), 'median_expression': expression.median().to_numpy()})
    return {'features': len(expression), 'samples': len(expression.columns), 'missing_values': int(missing.to_numpy().sum()), 'duplicate_feature_rows': int(expression.index.duplicated(keep=False).sum()), 'all_missing_features': int(missing.all(axis=1).sum()), 'per_sample': per_sample}
