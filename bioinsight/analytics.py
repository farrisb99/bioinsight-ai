"""Single-cohort exploratory analysis; no diagnostic or confirmatory claims."""
import json
from contextlib import closing
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from bioinsight.storage import connect, database_path, MAX_SAVED_CELLS


def load_dataset(dataset_id, path=None):
    path = database_path(path)
    if not path.is_file():
        raise ValueError('Save a dataset first.')
    with closing(connect(path)) as conn:
        row = conn.execute('SELECT n_samples,n_features,provenance FROM datasets WHERE dataset_id=?',(dataset_id,)).fetchone()
        if row is None:
            raise ValueError('Unknown dataset.')
        n, p, provenance = row
        if min(n,p)<1 or n*p>MAX_SAVED_CELLS:
            raise ValueError('Invalid or oversized stored matrix.')
        samples = pd.read_sql_query('SELECT sample_no,sample_id FROM samples WHERE dataset_id=? ORDER BY sample_no',conn,params=(dataset_id,))
        features = pd.read_sql_query('SELECT feature_no,feature_id FROM features WHERE dataset_id=? ORDER BY feature_no',conn,params=(dataset_id,))
        if not np.array_equal(samples.sample_no,np.arange(n)) or not np.array_equal(features.feature_no,np.arange(p)):
            raise ValueError('Stored sample or feature index is incomplete.')
        annotations = pd.read_sql_query('SELECT sample_no,field,value FROM annotations WHERE dataset_id=?',conn,params=(dataset_id,))
        metadata = annotations.pivot(index='sample_no',columns='field',values='value').reindex(range(n))
        metadata.index = pd.Index(samples.sample_id,name='sample_id')
        # Preserve feature row identity even if probe names repeat.
        values = np.empty(n*p,dtype=float)
        cursor = conn.execute('SELECT feature_no,sample_no,value FROM measurements WHERE dataset_id=? ORDER BY feature_no,sample_no',(dataset_id,))
        offset = 0
        while batch := cursor.fetchmany(20000):
            a = np.asarray(batch,dtype=float)
            expected = np.arange(offset,offset+len(a))
            if offset+len(a)>n*p or not np.array_equal(a[:,0],expected//n) or not np.array_equal(a[:,1],expected%n):
                raise ValueError('Stored measurement grid is incomplete or misaligned.')
            values[offset:offset+len(a)] = a[:,2]
            offset += len(a)
        if offset!=n*p or np.isinf(values).any():
            raise ValueError('Incomplete or non-finite stored measurements.')
    expression = pd.DataFrame(values.reshape(p,n),index=pd.Index(features.feature_id,name='feature_id'),columns=metadata.index)
    return metadata, expression, json.loads(provenance)


def select_groups(metadata, expression, field, a, b):
    if field not in metadata or a==b or not a or not b:
        raise ValueError('Choose two distinct annotation values.')
    if not metadata.index.is_unique or not metadata.index.equals(expression.columns):
        raise ValueError('Sample IDs must align exactly.')
    labels = metadata[field]
    keep = labels.isin([a,b])
    selected = labels[keep]
    if min(int((selected==a).sum()),int((selected==b).sum()))<3:
        raise ValueError('Select groups with at least three samples each.')
    return expression.loc[:,keep], selected


def variable_features(expression, top=500):
    x = expression.to_numpy(dtype=float)
    complete = np.isfinite(x).all(axis=1)
    var = np.zeros(len(x))
    var[complete] = np.var(x[complete],axis=1)
    eligible = np.flatnonzero(complete & np.isfinite(var) & (var>0))
    if len(eligible)<2:
        raise ValueError('At least two complete, variable features are required.')
    order = eligible[np.argsort(-var[eligible],kind='stable')][:int(top)]
    return order


def pca_analysis(expression, top=500, scale=False):
    ids = variable_features(expression,top)
    x = expression.iloc[ids].to_numpy().T
    if scale:
        x = (x-x.mean(axis=0))/x.std(axis=0)
    model = PCA(n_components=2,svd_solver='full')
    scores = model.fit_transform(x)
    return pd.DataFrame(scores,index=expression.columns,columns=['PC1','PC2']), model.explained_variance_ratio_, ids


def bh_adjust(p):
    p = np.asarray(p,dtype=float)
    out = np.full(p.shape,np.nan)
    good = np.flatnonzero(np.isfinite(p))
    if not len(good): return out
    if np.any((p[good]<0)|(p[good]>1)):
        raise ValueError('Invalid p-values.')
    order = good[np.argsort(p[good],kind='stable')]
    ranked = p[order]*len(order)/np.arange(1,len(order)+1)
    out[order] = np.minimum(1,np.minimum.accumulate(ranked[::-1])[::-1])
    return out


def compare_groups(expression, labels, a, b):
    if not labels.index.equals(expression.columns) or not labels.isin([a,b]).all() or a==b:
        raise ValueError('Group labels do not align with the selected expression data.')
    x = expression.to_numpy(dtype=float)
    xa, xb = x[:,labels.to_numpy()==a], x[:,labels.to_numpy()==b]
    if min(xa.shape[1],xb.shape[1])<3:
        raise ValueError('At least three samples in each group are required.')
    complete = np.isfinite(x).all(axis=1)
    ma, mb, p = (np.full(len(x),np.nan) for _ in range(3))
    ma[complete], mb[complete] = xa[complete].mean(axis=1),xb[complete].mean(axis=1)
    # Exclude zero within-group variance in either arm to avoid unstable tests.
    valid = complete.copy()
    valid[complete] = (xa[complete].var(axis=1,ddof=1)>0)&(xb[complete].var(axis=1,ddof=1)>0)
    if valid.any():
        p[valid] = stats.ttest_ind(xa[valid],xb[valid],axis=1,equal_var=False).pvalue
    reason = np.where(~complete,'missing/non-finite',np.where(~valid,'zero within-group variance',np.where(np.isfinite(p),'tested','non-finite p-value')))
    return pd.DataFrame({'feature_no':np.arange(len(x)), 'feature_id':expression.index.astype(str), 'mean_a':ma,'mean_b':mb,'mean_difference_b_minus_a':mb-ma,'p_value':p,'fdr_bh':bh_adjust(p),'status':reason})
