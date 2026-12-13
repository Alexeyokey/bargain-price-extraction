"""Two independent corrections, scoring the chosen amount before its boundaries."""
import rank_safe
import segments

def fit(train,data,pred):
    return rank_safe.fit(train,data,pred), segments.fit(train)

def apply(model,rows,data,pred):
    order, edges=model
    winners=rank_safe.apply(order,rows,data,pred)
    return segments.apply(edges,rows,winners)
