"""Category-specific restoration of missed buyer bids for v10."""
from guard import check_rows
from recover10 import run
from solve_v9 import infer

def reconcile(rows,data,edge,ctrl,mixed,recipe):
    restored=run(rows,data,ctrl,edge,recipe)
    result={k:(restored[k] if mixed[k]=='NONE' and ctrl[k]=='NONE' else mixed[k]) for k in rows}
    return check_rows(rows,result)

def infer10(rows,data,model,cfg):
    single=infer(rows,data,model,dict(cfg,dual=False))[1]
    mixed=infer(rows,data,model,cfg)[1] if cfg.get('dual') else single
    return reconcile(rows,data,model[0][1],single,mixed,cfg['recovery'])
