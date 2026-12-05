"""Read-only GEO Series metadata retrieval; no expression data or modelling."""
import hashlib
import re
from datetime import datetime, timezone

import requests

GEO_URL = 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi'


def validate_accession(value):
    accession = value.strip().upper()
    if not re.fullmatch(r'GSE[1-9][0-9]*', accession):
        raise ValueError('Enter a GEO Series accession such as GSE72267.')
    return accession


def parse_series(text, accession):
    """Parse SOFT fields, retaining repeated values rather than overwriting them."""
    accession = validate_accession(accession)
    fields = {}
    series_ids = []
    for line in text.splitlines():
        key, separator, value = line.partition(' = ')
        if not separator:
            continue
        if key == '^SERIES':
            series_ids.append(value.strip())
        elif key.startswith('!Series_'):
            fields.setdefault(key.removeprefix('!Series_'), []).append(value.strip())
    if series_ids != [accession] or fields.get('geo_accession') != [accession] or not fields.get('title'):
        raise ValueError('GEO did not return a matching Series record. Check the accession and try again.')
    return fields


def fetch_series(accession):
    accession = validate_accession(accession)
    response = requests.get(GEO_URL, params={'acc': accession, 'targ': 'self', 'view': 'brief', 'form': 'text'}, timeout=(10, 60))
    response.raise_for_status()
    raw = response.content
    # The observed GEO response contains UTF-8 despite requests' default decoding.
    # Fail on unknown encoding rather than silently corrupt scientific metadata.
    text = raw.decode('utf-8-sig')
    fields = parse_series(text, accession)
    return {
        'accession': accession,
        'source_url': response.url,
        'retrieved_utc': datetime.now(timezone.utc).isoformat(),
        'sha256_raw_response': hashlib.sha256(raw).hexdigest(),
        'fields': fields,
        'raw_text': text,
    }
