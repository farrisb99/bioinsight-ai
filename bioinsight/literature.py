"""Read-only public literature search. Bounded retry for transient network failures."""
import time
import requests

API = 'https://www.ebi.ac.uk/europepmc/webservices/rest/search'
TIMEOUT = (10, 45)  # connect, read (seconds)
RETRY_STATUS = {500, 502, 503, 504}


def search_literature(query, limit=10):
    if not query.strip():
        raise ValueError('Enter a literature query.')
    params = {'query': query, 'format': 'json', 'pageSize': min(max(int(limit), 1), 25), 'resultType': 'core'}
    for attempt in range(2):
        try:
            response = requests.get(API, params=params, timeout=TIMEOUT)
            response.raise_for_status()
            break
        except requests.RequestException as exc:
            transient = isinstance(exc, (requests.Timeout, requests.ConnectionError))
            if isinstance(exc, requests.HTTPError) and exc.response is not None:
                transient = exc.response.status_code in RETRY_STATUS
            if not transient:
                raise
            if attempt == 1:
                raise RuntimeError('Europe PMC did not respond successfully after two attempts. Check your internet connection or try the research workflow again later. No new literature evidence was retrieved; AI synthesis has not been started.') from exc
            time.sleep(2)
    records = response.json().get('resultList', {}).get('result', [])
    return [{'title': r.get('title', 'Untitled'), 'year': r.get('pubYear', ''), 'doi': r.get('doi', ''), 'abstract': r.get('abstractText', ''), 'url': f"https://europepmc.org/article/{r['source']}/{r['id']}" if r.get('source') and r.get('id') else ''} for r in records]
