"""Two-step, schema-constrained LLM tool planning with allowlisted execution.
Distinct from native function calling. No network except local Ollama.
"""
import json
from datetime import datetime, timezone
from bioinsight import agent, rag, local_agent

METRIC_FIELDS=('development','external','run_utc','internal_fold_means','external_metrics','external_confusion_counts','limitations')
ATTR_FIELDS=('top_model_attributions_log_odds','limitations')


def _json_call(model, messages, schema, stage, usage, context):
    payload={'model':model,'messages':messages,'stream':False,'think':False,'format':schema,
             'options':{'num_ctx':context,'num_predict':512 if stage=='plan' else 2048,'temperature':0}}
    result=local_agent._request('chat',payload)
    reason=result.get('done_reason')
    usage.append({'stage':stage,'done_reason':reason,**{k:result[k] for k in ('prompt_eval_count','eval_count','total_duration') if k in result}})
    if result.get('done') is not True or reason not in (None,'stop'):
        raise ValueError(f'{stage} incomplete: reason={reason!r}, generated={result.get("eval_count","unknown")}; answer withheld.')
    msg=result.get('message',{})
    if msg.get('tool_calls'): raise ValueError(f'Unexpected native tool call during {stage}; stopped.')
    raw=msg.get('content','')
    if not isinstance(raw,str) or not raw.strip(): raise ValueError(f'Empty {stage} response; answer withheld.')
    return raw


def run(question, packet, model='qwen3:4b', *, model_only=False):
    if model not in local_agent.MODELS: raise ValueError('Choose a supported local model.')
    if not question.strip() or len(question)>1500: raise ValueError('Invalid question.')
    local=packet.get('local'); docs=[] if model_only else packet.get('evidence',[])
    if model_only:
        if not local: raise ValueError('Run cross-study transfer evaluation first.')
    elif packet.get('status')!='review_required' or not 3<=len(docs)<=5:
        raise ValueError('Insufficient reviewed literature; use model-only mode for local metrics.')
    if local and local.get('id')!='M1': raise ValueError('Unexpected local source ID.')
    body=json.loads(local['text']) if local else None
    names=[n for n in agent.DESCRIPTIONS if (n!='read_literature' or docs) and (n not in ('read_model_metrics','read_model_attributions') or local)]
    # Require a source-bearing tool, not limitations alone; local-only must read metrics.
    source_tools=[n for n in names if n!='read_review_limits']
    schema={'type':'object','properties':{'tools':{'type':'array','items':{'type':'string','enum':names},'minItems':1,'maxItems':len(names)}},'required':['tools'],'additionalProperties':False}
    plan_prompt='Select the scientific read-only tools needed to answer the question. Do not answer the question yet. Return only JSON with the tools array. Select at least one evidence tool, not just review limits. '+('You must select read_model_metrics. ' if model_only else 'For model-performance questions select read_model_metrics if available. ')+ 'Available tools: '+json.dumps({n:agent.DESCRIPTIONS[n] for n in names})+' Schema: '+json.dumps(schema)
    usage=[]; trace=[]
    raw=_json_call(model,[{'role':'system','content':plan_prompt},{'role':'user','content':question}],schema,'plan',usage,4096)
    try: plan=json.loads(raw)
    except (TypeError,ValueError) as exc: raise ValueError('Invalid tool plan JSON; stopped.') from exc
    if not isinstance(plan,dict) or set(plan)!={'tools'} or not isinstance(plan['tools'],list): raise ValueError('Invalid tool plan; stopped.')
    chosen=plan['tools']
    if not 1<=len(chosen)<=len(names) or any(not isinstance(n,str) or n not in names for n in chosen) or len(set(chosen))!=len(chosen): raise ValueError('Unknown, duplicate or excessive planned tools; stopped.')
    if not any(n in source_tools for n in chosen) or (model_only and 'read_model_metrics' not in chosen): raise ValueError('Plan lacks required scientific evidence; stopped.')
    available={}; outputs={}
    for name in chosen:
        if name=='read_literature':
            outputs[name]=[{k:d[k] for k in ('id','title','text') if k in d} for d in docs]
            available.update({d['id']:d for d in docs})
        elif name in ('read_model_metrics','read_model_attributions'):
            fields=METRIC_FIELDS if name=='read_model_metrics' else ATTR_FIELDS
            outputs[name]={'id':'M1',**{k:body[k] for k in fields if k in body}}
            if name=='read_model_attributions':
                outputs[name]['top_model_attributions_log_odds']=[
                    {'probe_id':a['feature_id'],
                     'external_mean_absolute_SHAP_log_odds':a['mean_abs_shap'],
                     'development_mean_absolute_SHAP_log_odds':a['development_mean_abs_shap']}
                    for a in body.get('top_model_attributions_log_odds',[])]
            available['M1']=local
        else:
            outputs[name]={'limitations':packet.get('report',{}).get('limitations',[])}
        trace.append({'step':len(trace)+1,'tool':name,'status':'returned','selection':'LLM JSON plan; Python executed'})
    limitations=['No literature retrieved or supplied; cannot establish biological causes.'] if model_only else ['Reviewed abstracts only; not a systematic review.']
    answer_schema={'type':'object','properties':{'claims':{'type':'array','items':{'type':'object','properties':{'text':{'type':'string'},'sources':{'type':'array','items':{'type':'string','enum':list(available)},'minItems':1}},'required':['text','sources'],'additionalProperties':False},'maxItems':5},'limitations':{'type':'array','items':{'type':'string'},'maxItems':4}},'required':['claims','limitations'],'additionalProperties':False}
    system=rag.INSTRUCTIONS+' ROC-AUC measures ranking, not accuracy. A below-chance point estimate does not prove inverse prediction or overfitting. Do not speculate as fact. Give at most five concise claims and three limitations. '+ ' '.join(limitations)
    raw=_json_call(model,[{'role':'system','content':system},{'role':'user','content':json.dumps({'question':question,'tool_outputs':outputs},ensure_ascii=False,allow_nan=False)}],answer_schema,'synthesis',usage,4096 if model_only else 16384)
    answer=rag.validate_answer(raw,list(available.values()))
    if len(answer['claims'])>5 or len(answer['limitations'])>4: raise ValueError('Answer exceeds schema bounds; withheld.')
    if model_only: answer['limitations'].append(limitations[0])
    return {'answer':answer,'trace':trace,'usage':usage,'model':model,'provider':'Ollama local','routing':'schema-constrained LLM plan (not native tool calling)','model_only':model_only,'completed_utc':datetime.now(timezone.utc).isoformat(),'citation_check':'ID membership only; human claim review required.'}
