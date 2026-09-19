"""Sentence-level evidence ledger for the frozen v1 text."""
from pathlib import Path
import re
import csv
import json

HERE=Path(__file__).resolve().parent
md=(HERE/'comment_v1.md').read_text(encoding='utf8')
body=md.split('## Main Text\n')[1].split('## Open Research\n')[0]
paras=[p.strip() for p in re.split(r'\n\s*\n',body) if p.strip() and not p.strip().startswith(('###','\\['))]
assert len(paras)==18
sources={
1:'Qin main p.4 §2.2.3; p.7 Table 1; SI Text S1 Step 1; evidence_matrix Claims 1,3,7.',
2:'Qin main p.4 §2.2.3; SI XML paragraphs 28–36; evidence_matrix Claims 2,3.',
3:'SI formula/XML paragraphs 31–33; audit/leakage_diagnostic_window13.json; statsmodels v0.14.2 source; SI S2.',
4:'Equation 1 and sigma-field definition; audit/LEAKAGE_PROOF.md; src/decomposition_centered.py; SI endpoint rule.',
5:'Algebraic subtraction of Equation 1; audit/LEAKAGE_PROOF.md; audit/leakage_oracle_metrics.csv.',
6:'Equation 2; y=T+S+R; 60-month input definition; audit/LEAKAGE_PROOF.md. No claim of learned exact inversion.',
7:'Qin main p.6 §2.3 Eqs.7–8; src/model_sgru.py::recursive_forecast; decomposition information argument.',
8:'data/provenance.json; data/pdo_monthly.csv; results/config.json; src/decomposition_causal.py.',
9:'Qin architecture/SI settings; results/config.json and compute/package.json; SI S1–S4; v1_verification.json pairing checks.',
10:'results/predictions/seed_00.npz; results/compute/training_data.npz; src/evaluate.py; SI S3–S4.',
11:'results/summary.csv; results/table_B.csv; results/block_length_sensitivity.csv; Figure 1; SI S4; evidence_statistics.csv.',
12:'experiments/ewma_robustness.py; results_ewma/config.json; compute/cuda_environment.json; SI S9.',
13:'Geometric-series identities for EWMA; results_ewma/config.json and summary.csv; future perturbation assertions; v1_verification.json.',
14:'results/summary.csv; results/arima_paper_baseline/metrics.csv; results/fixed_model_intervention/metrics.csv; results_ewma/summary.csv; SI S2,S3,S6.',
15:'results/table_A.csv; results/interpretations/summary_common_origins.csv; statsmodels source; SI formula and S5; code provenance limitation.',
16:'data/provenance.json; SI S1,S4,S9; equal-weight filter phase identity; evidence_matrix unresolved details.',
17:'src/decomposition_rolling.py; data/provenance.json; src/evaluate.py; SI S2–S4; scope restriction.',
18:'Equation 1; results/table_B.csv; baseline and EWMA outputs; conclusion_strength.md. Recommendations conditional on documented method.'}

def sentences(p):
    # Mask equations and abbreviations before splitting; retain exact source sentence text.
    literals=[]
    def mask(m):literals.append(m.group());return f'ZZTOKEN{len(literals)-1}ZZ'
    p=re.sub(r'\\\(.*?\\\)',mask,p)
    p=p.replace('et al.','et al<DOT>').replace('n.d.','n<DOT>d<DOT>').replace('e.g.','e<DOT>g<DOT>')
    result=re.split(r'(?<=[.!?])\s+(?=[A-Z])',p)
    def restore(v):
        v=v.replace('<DOT>','.')
        for i,x in enumerate(literals):v=v.replace(f'ZZTOKEN{i}ZZ',x)
        return v
    return [restore(v) for v in result]

records=[]
for i,p in enumerate(paras,1):
    for j,sentence in enumerate(sentences(p),1):
        category='Supported'
        if i in [2,3,4,5,6,7,8,9,10,12]: category='Directly demonstrated'
        if i==1 and j in [1,2]:category='Directly demonstrated'
        if i==3 and j==5:category='Supported'
        if i==11 and j in [2,3,4,5]:category='Directly demonstrated'
        if i==13 and j in [1,2,3,4,5]:category='Directly demonstrated'
        if i==18 and ('warrants' in sentence or 'evaluation' in sentence):category='Suggested'
        if i==15 and 'requires clarification' in sentence:category='Suggested'
        if 'may require' in sentence:category='Suggested'
        records.append(dict(id=f'M{i:02d}.{j:02d}',sentence=sentence,classification=category,source=sources[i]))
for section,nextsection,prefix,source in [
    ('Abstract','Plain Language Summary','A','Main-text evidence M01–M18; results/table_B.csv and results_ewma/summary.csv.'),
    ('Plain Language Summary','Main Text','P','Main-text evidence M02–M07 and M11–M17; conceptual paraphrase.'),
    ('Figure Caption','References','F','build_v1_assets.py; results/summary.csv and table_B.csv; data/qin_table1_reported.csv; SI S9.')]:
    text=md.split('## '+section+'\n')[1].split('## '+nextsection+'\n')[0].strip()
    for i,sentence in enumerate(sentences(text),1):
        category='Suggested' if 'warrant' in sentence else 'Supported'
        records.append(dict(id=f'{prefix}{i:02d}',sentence=sentence,classification=category,source=source))
keypoints=md.split('## Key Points\n')[1].split('## Abstract\n')[0]
for i,p in enumerate([p[2:] for p in keypoints.splitlines() if p.startswith('- ')],1):
    records.append(dict(id=f'K{i}',sentence=p,classification=['Directly demonstrated','Supported','Suggested'][i-1],source='M02–M07; M11–M18.'))
for i in range(1,5):
    records.append(dict(id=f'E{i}',sentence=f'Equation {i}',classification='Directly demonstrated',source=['SI original formula and additive identity.','Algebraic consequence of Equation 1; audit/LEAKAGE_PROOF.md.','Defined causal trailing estimator; src/decomposition_causal.py.','Defined EWMA estimator; experiments/ewma_robustness.py.'][i-1]))

header=['# Sentence-level claim audit','',
    'Classification refers to this reconstruction, not authentication of the original execution. **Directly demonstrated** = supplied text, algebra, code behavior, or recorded number. **Supported** = interpretation supported by the stated evidence with its limits. **Suggested** = recommendation or possibility that is not asserted as measured fact. **Speculative** = unsupported attribution; no such claim is retained as a conclusion.','',
    'Identifiers Mpp.ss refer to paragraph/sentence order in the Main Text; A/P/F/K identify Abstract, Plain Language Summary, Figure Caption, and Key Points. Equations have separate E identifiers. The source column applies to the exact sentence shown. Open Research explicitly marks the public archive as a draft completion item; it does not assert an existing deposit.','',
    '| ID | Exact statement | Classification | Evidence / boundary |','|---|---|---|---|']
for r in records:
    header.append('| '+' | '.join(str(r[k]).replace('|','\\|').replace('\n',' ') for k in ['id','sentence','classification','source'])+' |')
header += ['','## Claims excluded after review','',
    '- The original authors necessarily used our precise code or data vintage: not established.',
    '- All published SGRU improvement is caused by future-information leakage: not identified by these interventions.',
    '- GRU recursion itself inserts future observations: contradicted by the documented recursion and our implementation.',
    '- A causal decomposition must perform poorly for every tuning or data set: not tested.',
    '- The EWMA control eliminates all phase/representation confounding: false; it tests a second causal representation.',
    '- The annual experiment has the same numerical degradation: not evaluated.',
    '- Thirty seeds provide thirty independent climate histories: false.',
    '', 'Numeric means, SD, seed CIs, time-block CIs, adjusted p-values and paired effect sizes are retained at full precision in `evidence_statistics.csv`. The preprocessing pairing and all 180 EWMA metric rows were independently checked by `build_v1_assets.py`.']
(HERE/'claim_audit.md').write_text('\n'.join(header)+'\n',encoding='utf8')
with (HERE/'claim_audit.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['id','sentence','classification','source']);writer.writeheader();writer.writerows(records)
print(json.dumps({'audited_statements':len(records),'main_paragraphs':len(paras),'categories':{c:sum(r['classification']==c for r in records) for c in ['Directly demonstrated','Supported','Suggested','Speculative']}},indent=2))
