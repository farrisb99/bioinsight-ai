"""Persistent public abstract store and exact local vector search (no cloud APIs)."""
import hashlib
import json
import sqlite3
import textwrap
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
import requests
from bioinsight import rag

from bioinsight.paths import data_root

DB_NAME = 'knowledge.sqlite3'
MODEL = 'nomic-embed-text:v1.5'
BASE = 'http://127.0.0.1:11434/api/'
INDEX_VERSION = 'title-chunks-1400-nomic-prefix-v1'


def connect(path=None):
    path = path if path is not None else data_root() / DB_NAME
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    db=sqlite3.connect(path, timeout=15)
    db.row_factory=sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript('''CREATE TABLE IF NOT EXISTS papers (
      url TEXT PRIMARY KEY, title TEXT NOT NULL, year TEXT NOT NULL, text TEXT NOT NULL,
      truncated INTEGER NOT NULL, sha256 TEXT NOT NULL, retrieved_utc TEXT NOT NULL, query TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS vectors (
      url TEXT NOT NULL REFERENCES papers(url) ON DELETE CASCADE, chunk INTEGER NOT NULL,
      model_key TEXT NOT NULL, sha256 TEXT NOT NULL, vector TEXT NOT NULL,
      PRIMARY KEY(url,chunk,model_key));''')
    return db


def save_documents(docs, query, path=None):
    """Store public abstracts independently of embedding availability; refresh changed records."""
    if not query.strip() or len(query)>500: raise ValueError('Invalid query.')
    count=0
    with closing(connect(path)) as db, db:
        for d in docs:
            url=d['url']; parsed=urlparse(url)
            if parsed.scheme!='https' or parsed.netloc!='europepmc.org' or not parsed.path.startswith('/article/'):
                raise ValueError('Only Europe PMC article records may be stored.')
            title=d['title']; text=d['text']; year=str(d.get('year',''))
            if not title.strip() or not text.strip() or len(title)>400 or len(text)>6000: raise ValueError('Invalid abstract record.')
            truncated=int(bool(d.get('truncated',False)))
            sha=hashlib.sha256(json.dumps([title,year,text,truncated],ensure_ascii=False).encode()).hexdigest()
            old=db.execute('SELECT sha256 FROM papers WHERE url=?',(url,)).fetchone()
            if old and old['sha256']==sha: continue
            db.execute('DELETE FROM vectors WHERE url=?',(url,))
            db.execute('INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?)',(url,title,year,text,truncated,sha,datetime.now(timezone.utc).isoformat(),query))
            count+=1
    return count


def papers(path=None):
    with closing(connect(path)) as db:
        return [dict(r) for r in db.execute('SELECT * FROM papers ORDER BY url')]


def chunks(paper):
    return textwrap.wrap(paper['text'],width=1400,break_long_words=True,break_on_hyphens=False)


def _request(endpoint,payload=None):
    try:
        with requests.Session() as session:
            session.trust_env = False
            r = session.request('GET' if payload is None else 'POST', BASE + endpoint, json=payload,
                                timeout=(5, 15 if payload is None else 90), allow_redirects=False)
            if r.status_code != 200:
                raise ValueError(f'Local Ollama HTTP {r.status_code}')
            return r.json()
    except (requests.RequestException,ValueError) as e:
        raise ValueError('Local Ollama embedding request failed. Check service and run ollama pull '+MODEL+'.') from e


def model_key():
    rows=_request('tags').get('models',[])
    for row in rows:
        if row.get('name')==MODEL or row.get('model')==MODEL:
            digest=row.get('digest')
            if isinstance(digest,str) and digest: return MODEL+'|'+digest+'|'+INDEX_VERSION
    raise ValueError('Embedding model not installed. Run ollama pull '+MODEL)


def _unit(vectors,n):
    a=np.asarray(vectors,dtype=float)
    if a.shape!=(n,768) or not np.isfinite(a).all(): raise ValueError('Invalid or incomplete embedding response.')
    norm=np.linalg.norm(a,axis=1)
    if not np.isfinite(norm).all() or np.any(norm==0): raise ValueError('Invalid embedding norm.')
    return a/norm[:,None]


def embed(texts):
    result=_request('embed',{'model':MODEL,'input':texts,'truncate':False,'keep_alive':'1m'})
    return _unit(result.get('embeddings'),len(texts))


def index(path=None):
    key=model_key(); count=0
    for p in papers(path):
        parts=chunks(p)
        with closing(connect(path)) as db:
            n=db.execute('SELECT COUNT(*) FROM vectors WHERE url=? AND model_key=? AND sha256=?',(p['url'],key,p['sha256'])).fetchone()[0]
        if n==len(parts): continue
        vec=embed(['search_document: '+p['title']+'\n'+part for part in parts])
        if model_key()!=key: raise ValueError('Embedding model changed during indexing; retry.')
        with closing(connect(path)) as db, db:
            current=db.execute('SELECT sha256 FROM papers WHERE url=?',(p['url'],)).fetchone()
            if not current or current['sha256']!=p['sha256']: raise ValueError('Abstract changed during indexing; retry.')
            db.execute('DELETE FROM vectors WHERE url=? AND model_key=?',(p['url'],key))
            db.executemany('INSERT INTO vectors VALUES (?,?,?,?,?)',[(p['url'],i,key,p['sha256'],json.dumps(row.tolist(),allow_nan=False)) for i,row in enumerate(vec)])
        count+=1
    return count


def search(question,topic='',mode='semantic',path=None,k=5):
    if not question.strip() or len(question)>1500: raise ValueError('Enter a question of 1–1500 characters.')
    if not 1<=k<=5: raise ValueError('Return 1–5 documents.')
    docs=[{**p,'id':'K'+str(i+1)} for i,p in enumerate(papers(path))]
    if topic.strip(): docs=rag.filter_topic(docs,topic)
    if not docs:return []
    if mode=='lexical': return rag.rank(question,docs,k=k)
    if mode!='semantic': raise ValueError('Unknown search mode.')
    key=model_key(); q=embed(['search_query: '+question])[0]
    if model_key()!=key: raise ValueError('Embedding model changed during search; retry.')
    matches=[]
    with closing(connect(path)) as db:
        for p in docs:
            rows=list(db.execute('SELECT chunk,vector FROM vectors WHERE url=? AND model_key=? AND sha256=? ORDER BY chunk',(p['url'],key,p['sha256'])))
            parts=chunks(p)
            if [r['chunk'] for r in rows]!=list(range(len(parts))): continue
            mat=_unit([json.loads(r['vector']) for r in rows],len(parts)); scores=mat@q
            best=int(np.argmax(scores))
            matches.append({**p,'score':float(scores[best]),'matched_excerpt':parts[best],'embedding_key':key})
    if not matches: raise ValueError('No matching indexed abstracts. Build the local vector index first, or use lexical search.')
    return sorted(matches,key=lambda x:(-x['score'],x['url']))[:k]
