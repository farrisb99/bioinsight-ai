import hashlib
from unittest.mock import Mock, patch

import pytest
import requests
from bioinsight.geo import fetch_series, parse_series, validate_accession

SOFT = """^SERIES = GSE72267
!Series_title = Drug-naïve Parkinson’s disease
!Series_geo_accession = GSE72267
!Series_summary = Text with = retained
!Series_sample_id = GSM123
!Series_sample_id = GSM124
!Series_platform_id = GPL571
"""


def test_parser_preserves_repeated_fields_and_unicode():
    data = parse_series(SOFT, 'GSE72267')
    assert data['sample_id'] == ['GSM123', 'GSM124']
    assert data['title'] == ['Drug-naïve Parkinson’s disease']
    assert data['summary'] == ['Text with = retained']


@pytest.mark.parametrize('accession', ['GPL571', 'GSE0', 'GSE72267&other=true', ''])
def test_invalid_accession(accession):
    with pytest.raises(ValueError):
        validate_accession(accession)


@pytest.mark.parametrize('body', ['<html>Not found</html>', SOFT.replace('GSE72267', 'GSE123')])
def test_reject_invalid_response(body):
    with pytest.raises(ValueError):
        parse_series(body, 'GSE72267')


def test_fetch_with_mocked_response():
    response = Mock(content=SOFT.encode('utf-8'), url='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE72267')
    with patch('bioinsight.geo.requests.get', return_value=response) as get:
        result = fetch_series(' gse72267 ')
    response.raise_for_status.assert_called_once()
    assert get.call_args.kwargs['params']['view'] == 'brief'
    assert result['fields']['title'][0] == 'Drug-naïve Parkinson’s disease'
    assert result['sha256_raw_response'] == hashlib.sha256(SOFT.encode()).hexdigest()
    assert result['retrieved_utc'].endswith('+00:00')


def test_http_error_propagates():
    response = Mock()
    response.raise_for_status.side_effect = requests.HTTPError('HTTP 503')
    with patch('bioinsight.geo.requests.get', return_value=response):
        with pytest.raises(requests.HTTPError):
            fetch_series('GSE72267')
