import gzip
import pytest
from bioinsight.matrix import parse_matrix, audit_matrix, matrix_directory, valid_filename, list_matrices, fetch_matrix

TEXT = '''!Series_geo_accession\t"GSE72267"
!Sample_geo_accession\t"GSM1"\t"GSM2"
!Sample_characteristics_ch1\t"condition: control"\t"condition: disease"
!Sample_characteristics_ch1\t"age: 40"\t"age: 50"
!series_matrix_table_begin
"ID_REF"\t"GSM2"\t"GSM1"
"probe1"\t2.5\t0
"probe2"\tNA\t1
"probe2"\t3\t4
!series_matrix_table_end
'''

def raw(text=TEXT):
    return gzip.compress(text.encode())

def test_parse_align_and_audit():
    samples, exp = parse_matrix(raw(), 'GSE72267')
    assert list(exp.columns) == list(samples.index) == ['GSM1','GSM2']
    assert samples.loc['GSM1','characteristics_ch1 [2]'] == 'age: 40'
    assert exp.loc['probe1','GSM1'] == 0
    audit = audit_matrix(exp)
    assert audit['missing_values'] == 1
    assert audit['duplicate_feature_rows'] == 2
    assert audit['features'] == 3

@pytest.mark.parametrize('text', [TEXT.replace('GSE72267','GSE1'), TEXT.replace('GSM2','GSM1'), TEXT.replace('2.5\t0','2.5'), TEXT.replace('2.5','invalid'), TEXT.replace('2.5','inf'), TEXT.replace('!series_matrix_table_end',''), TEXT.replace('"GSM2"\t"GSM1"','"GSM3"\t"GSM1"'), TEXT.replace('"age: 40"\t"age: 50"','"age: 40"')])
def test_reject_bad_data(text):
    with pytest.raises(ValueError):
        parse_matrix(raw(text), 'GSE72267')

def test_paths():
    assert matrix_directory('GSE1').endswith('/GSEnnn/GSE1/matrix/')
    assert matrix_directory('GSE72267').endswith('/GSE72nnn/GSE72267/matrix/')
    assert matrix_directory('GSE6613').endswith('/GSE6nnn/GSE6613/matrix/')
    assert valid_filename('GSE72267','GSE72267-GPL571_series_matrix.txt.gz')
    assert not valid_filename('GSE72267','../GSE72267_series_matrix.txt.gz')

def test_discovery(monkeypatch):
    class Response:
        text = '<a href="../">parent</a><a href="GSE72267_series_matrix.txt.gz">file</a><a href="GSE1_series_matrix.txt.gz">other</a>'
        def raise_for_status(self): pass
    monkeypatch.setattr('bioinsight.matrix.requests.get', lambda *a, **k: Response())
    assert list_matrices('GSE72267') == ['GSE72267_series_matrix.txt.gz']

def test_provenance(monkeypatch):
    monkeypatch.setattr('bioinsight.matrix._download', lambda url: raw())
    r = fetch_matrix('GSE72267','GSE72267_series_matrix.txt.gz')
    assert len(r['provenance']['sha256_compressed_file']) == 64
    assert r['provenance']['accession'] == 'GSE72267'



def test_discovery_fallback(monkeypatch):
    import requests
    from bioinsight.matrix import discover_matrices
    def forbidden(accession):
        raise requests.HTTPError('403 Forbidden')
    monkeypatch.setattr('bioinsight.matrix.list_matrices', forbidden)
    monkeypatch.setattr('bioinsight.matrix.fetch_series', lambda a: {'fields': {'platform_id': ['GPL571']}})
    files, reason = discover_matrices('GSE72267')
    assert files == ['GSE72267_series_matrix.txt.gz', 'GSE72267-GPL571_series_matrix.txt.gz']
    assert '403' in reason


def test_discovery_success(monkeypatch):
    from bioinsight.matrix import discover_matrices
    monkeypatch.setattr('bioinsight.matrix.list_matrices', lambda a: ['GSE72267_series_matrix.txt.gz'])
    assert discover_matrices('GSE72267') == (['GSE72267_series_matrix.txt.gz'], None)


def test_local_upload_provenance():
    from bioinsight.matrix import matrix_record
    record = matrix_record(raw(), 'GSE72267', 'GSE72267_series_matrix.txt.gz')
    assert record['provenance']['ingestion_method'] == 'local_upload'
    assert record['provenance']['source_url'] is None
    with pytest.raises(ValueError):
        matrix_record(raw(), 'GSE1', 'GSE1_series_matrix.txt.gz')
