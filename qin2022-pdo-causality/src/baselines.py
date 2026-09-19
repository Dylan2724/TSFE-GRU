import numpy as np

def persistence(y, origins, horizon=6):
    return np.repeat(y[origins, None], horizon, axis=1)

def fit_ar(y, max_order=60):
    """OLS AR(p), intercept, training-only BIC, common estimation rows for all p."""
    y = np.asarray(y)
    times = np.arange(max_order, len(y))
    all_x = np.column_stack((np.ones(len(times)), *[y[times-j] for j in range(1, max_order+1)]))
    best = None
    for p in range(1, max_order+1):
        x = all_x[:, :p+1]
        coef = np.linalg.lstsq(x, y[times], rcond=None)[0]
        mse = np.mean((y[times]-x@coef)**2)
        bic = len(times)*np.log(max(mse, 1e-20))+(p+1)*np.log(len(times))
        if best is None or bic < best['bic']:
            best = dict(order=p, bic=float(bic), coefficients=coef)
    return best

def predict_ar(fit, histories, horizon=6):
    x = np.array(histories, copy=True)
    p, coef = fit['order'], fit['coefficients']
    out = []
    for _ in range(horizon):
        pred = coef[0] + x[:, -p:][:, ::-1]@coef[1:]
        out.append(pred)
        x = np.column_stack((x[:, 1:], pred))
    return np.stack(out, axis=1)
