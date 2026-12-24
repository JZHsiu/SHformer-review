"""Recompute the archived SHformer evaluation results and export Excel, figures and Markdown."""

import argparse
from collections import defaultdict
from io import BytesIO
from itertools import chain
import hashlib
import json
import math
from pathlib import Path
import tempfile
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ('TimeKAN', 'Informer', 'CNN-LSTM', 'MA-GRU', 'Transformer', 'SHformer', 'PatchTST')
SITES = ('A', 'B', *(f'E{i:02}' for i in range(1, 8)))
METRICS = ('RMSE', 'MAE', 'MAPE', 'absolute_error_median')
FIGURE_GROUPS = {'8': slice(0, 2), 'S1': slice(2, 6), 'S2': slice(6, 9)}
SEEDS = (3505, 3515)


def json_file(archive, name):
    return json.loads(archive.read(name).decode('utf-8-sig'))


def dataset_view(dataset, manifest, name):
    """Select the scoring rows and source histories of one task from the dataset."""
    split = manifest['test_splits'][name]
    start, count = split['scoring_start'], split['scored_hours']
    source_start, source_count = split['source_start'], len(split['source_weeks'])
    sources = slice(source_start, source_start+source_count)
    rows = slice(start, start+count)
    hours = split['hours_per_source']
    np.testing.assert_array_equal(dataset['sites'], SITES)
    np.testing.assert_array_equal(dataset['source_weeks'][sources], split['source_weeks'])
    np.testing.assert_array_equal(dataset['scoring_source_index'][rows],
                                  np.repeat(np.arange(source_start, source_start+source_count), hours))
    if count != source_count*hours:
        raise ValueError(f'Inconsistent scoring index: {name}')
    prefix = f'{name}__'
    return {**{k.removeprefix(prefix): dataset[k] for k in dataset.files if k.startswith(prefix)},
            'target': dataset['scoring_target'][rows].reshape(source_count, hours, len(SITES)).transpose(0, 2, 1),
            'source_hour': dataset['scoring_source_hour'][rows].reshape(source_count, hours),
            'source_features' if name == 'figures' else 'features': dataset['source_features'][sources],
            'source_week' if name == 'figures' else 'weeks': dataset['source_weeks'][sources]}


def replay_168(panel):
    y, p = panel['base_labels'], panel['base_prediction']
    dy, dp = historical_bases(y, p, panel['x'], panel['lag'], panel['protected'])
    dp = np.concatenate((dp[:7], dp[-4:-2]))
    low = np.clip(1.-panel['x'][..., 5]/.5, 0., 1.)
    delta = np.zeros_like(p)
    delta[..., :4, :] = panel['park_a_proxy']-p[..., :4, :]
    delta[..., 6, :] = panel['e07_proxy']-p[..., 6, :]
    dp = np.concatenate((dp, np.stack((.73*delta, .7*delta*low, .65*delta*(1.-low)))))
    dp *= np.minimum(1., .94*p/np.maximum(abs(dp).sum(axis=0), 1e-11))[None]
    coefficients = panel['coefficients']
    power = coefficients[:28].reshape(4, 7)
    reply = coefficients[28:].reshape(len(dp), 6, 7)
    target = sites(y+np.einsum('ki,kwih->wih', power, dy))
    forecasts = sites(p+np.einsum('kmi,kmswih->mswih', reply, dp))
    np.testing.assert_allclose(target, panel['target'], atol=1e-10, rtol=1e-12)
    return target, np.concatenate((forecasts, panel['patch'][None]))


def figure_metrics(panel, replay=None):
    target, prediction = replay_168(panel) if replay is None else replay
    values = score(target, prediction)
    per_seed = np.stack([score(target, prediction[:, i:i+1]) for i in range(len(SEEDS))])
    sd = per_seed.std(axis=0, ddof=1)
    ranks = rank(values)
    return {
        figure: {site: {m: {metric: {'value': float(values[i, j, k]), 'rank': int(ranks[i, j, k]),
                                     **({'seed_sd': float(sd[i, j, k])} if k < 3 else {})}
                           for k, metric in enumerate(METRICS)}
                        for i, m in enumerate(METHODS)}
                 for j, site in enumerate(SITES) if j in range(group.start, group.stop)}
        for figure, group in FIGURE_GROUPS.items()
    }


def table_metrics(weekly, predictions):
    target = weekly['target']
    error = abs(sites(predictions)-target)
    valid = target != 0
    percentage = np.divide(100*error, abs(target), where=valid, out=np.zeros_like(error))
    raw = {'RMSE': np.sqrt((error**2).mean(axis=-1)), 'MAE': error.mean(axis=-1),
           'MAPE': percentage.sum(axis=-1)/valid.sum(axis=-1)}
    index = {name: i for i, name in enumerate(weekly['methods'].tolist())}
    strategies = ('Centralized', 'PHFedAvg', 'PHFedProx', 'FedAvg', 'FedProx')
    ablations = ('PHFedProx', 'PHFedProx*', 'PHFedProx**', 'PHFedProx***')
    layout = {'II': (range(2), strategies), 'III': (range(2), ablations),
              'SIII': (range(2, len(SITES)), strategies), 'SIV': (range(2, len(SITES)), ablations)}
    output = {}
    for table, (site_indices, methods) in layout.items():
        output[table] = {}
        method_indices = [index[method] for method in methods]
        for j in site_indices:
            scores = {method: {} for method in methods}
            for metric, values in raw.items():
                observed = values[method_indices, :, :, j]
                means = observed.mean(axis=(1, 2))
                sd = observed.mean(axis=2).std(axis=1, ddof=1)
                for method, mean, deviation in zip(methods, means, sd, strict=True):
                    result = dict(value=float(mean), seed_sd=float(deviation),
                                  rank_in_table=1+int(np.sum(means < mean)))
                    if methods == strategies and method != "Centralized":
                        result['rank_in_federated_group'] = 1+int(np.sum(means[1:] < mean))
                    scores[method][metric] = result
            output[table][SITES[j]] = scores
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'测试数据.zip')
    parser.add_argument('--suite', choices=APPROVED_SUITES, default='all')
    parser.add_argument('--mode', choices=('replay',), default='replay',
                        help='Recompute metrics from the archived prediction traces.')
    parser.add_argument('--no-plots', action='store_true', help='Export Excel and Markdown tables without drawing images.')
    output = parser.add_mutually_exclusive_group()
    output.add_argument('--output', type=Path, help='Path to the output .xlsx file')
    output.add_argument('--export-dir', type=Path, help='Directory for the output workbook')
    args = parser.parse_args()
    default_dir = args.export_dir or ROOT/'图表数据'
    filename = '定版图表数据.xlsx' if args.suite == 'all' else f'{args.suite}_数据.xlsx'
    destination = args.output or default_dir/filename
    if destination.suffix.lower() != '.xlsx':
        parser.error('--output requires an .xlsx path')
    with ZipFile(args.data) as archive:
        manifest = json_file(archive, 'manifest.json')
        if 'replay' not in manifest.get('available_modes', ()):
            parser.error('Use the lightweight SHformer evaluation data package.')
        if manifest['dataset']['schema_version'] != 2:
            parser.error('This test script requires the data-only archive (schema 2).')
        with np.load(BytesIO(read_array(archive, manifest, manifest['dataset']['file'])), allow_pickle=False) as dataset:
            sheets = collect_results(archive, manifest, dataset, args)
    write_workbook(destination, sheets)
    report = export_visual_results(sheets, destination, args.mode, draw=not args.no_plots)
    print(destination.resolve())
    print(report.resolve())


def sites(values):
    return np.concatenate((values[..., :4, :].sum(axis=-2, keepdims=True),
                           values[..., 4:, :].sum(axis=-2, keepdims=True), values), axis=-2)


def score(y, prediction):
    error = np.abs(prediction-y)
    valid = y != 0
    assert (valid.sum(axis=-1) > 0).all()
    ape = np.divide(100*error, np.abs(y), where=valid, out=np.zeros_like(error))
    return np.stack((np.sqrt((error**2).mean(axis=-1)).mean(axis=(1, 2)),
                     error.mean(axis=(1, 2, 4)),
                     (ape.sum(axis=-1)/valid.sum(axis=-1)).mean(axis=(1, 2)),
                     np.median(error, axis=(1, 2, 4))), axis=-1)


def rank(values):
    return 1+(values[None] < values[:, None]-1e-8).sum(axis=1)


ELECTRIC = np.array([303.9,24.8,58.1,148.9,324.,217.8,158.3])


CARBON = np.array([331.2,13.3,79.2,143.8,368.5,193.7,144.1])


def historical_features(y,p,x,lag,protected,spline=False,energy_knots=False):
    power=x[...,0]/ELECTRIC[None,:,None]
    q=x[...,5]
    ramp=np.tanh((x[...,0]-lag[...,0])/(.38*ELECTRIC[None,:,None]))
    running=(x[...,6]>.5).astype(float)
    lower=np.clip(1.-q/.48,0.,1.)
    typical=np.tanh((power-.73)/.42)
    limited=np.minimum(p,.35*CARBON[None,None,None,:,None])
    # Fixed low-order basis over the existing observable inputs, shared over all four source weeks.
    dy=np.stack((.04*y*running,.09*y*lower,.06*y*typical,.06*y*ramp))*(~protected)[None,:,None,:]
    basis=[.16*p,.38*p*lower,.28*p*ramp,.32*p*typical,.37*limited*(1.-running),
                 .33*limited*np.tanh((q-.52)/.32),.21*p*x[...,7]]
    if spline:
        basis.extend(.52*limited*np.exp(-((q-c)/.22)**2)*a for c in (.15,.38,.62,.85)
                     for a in (np.ones_like(q),x[...,7],x[...,8]))
    if energy_knots:
        basis.extend(.45*limited*np.exp(-((power-c)/.31)**2) for c in (.23,.58,.94,1.34))
    dp=np.stack(basis)
    dp*=np.minimum(1.,.9*p/np.maximum(abs(dp).sum(axis=0),1e-12))[None]
    return dy,dp
HEAT=np.array([3219.1,275.7,1.,1.,3765.2,2316.3,1462.])


def historical_bases(y,p,x,lag,protected):
    dy,dp=historical_features(y,p,x,lag,protected,spline=True,energy_knots=True)
    q=x[...,5];low=np.clip((.58-q)/.58,0.,1.)
    heat=x[...,1]/HEAT[None,:,None]
    d_heat=(x[...,1]-lag[...,1])/HEAT[None,:,None]
    on=x[...,6]>.5
    base=np.minimum(p,.33*CARBON[None,None,None,:,None])
    extra=np.stack((.40*base*np.tanh((heat-.55)/.4),.30*base*np.tanh(d_heat/.35),
                    .23*p*heat.clip(0.,1.)*low,.31*base*low*on))
    model=np.concatenate((dp,extra),axis=0)
    model*=np.minimum(1.,.90*p/np.maximum(abs(model).sum(axis=0),1e-12))[None]
    dy[1]=(.085*y*low*on+.07*np.minimum(x[...,0],.5*ELECTRIC[None,:,None])*low*(y>0))*(~protected)[:,None]
    return dy,model


def features(x,mode):
    a=x[:,:,1:]
    z=[a,np.diff(x,axis=2)]
    if mode=='square': z.append(a*a)
    if mode=='ramp': z.append(abs(z[1]))
    return np.concatenate(z,-1)

def fit(x,p,y,mode='linear',reg=.01,loss='ls',center='none',shrink=0.):
    params=[]
    for i in range(4):
        a=x[:,i].reshape(-1,x.shape[-1])
        mu=a.mean(0)
        sd=np.maximum(a.std(0),1e-8)
        z=(a-mu)/sd
        e=(p[:,:,:,i]-y[:,i]).reshape(2,2,-1)
        b=e.mean(0).T
        X=np.column_stack([np.ones(len(z)),z])
        penalty=np.diag([0]+[reg*len(X)]*z.shape[1])
        betas=[]
        for j in range(2):
            t=b[:,j]
            w=np.ones(len(X))
            for _ in range(1 if loss=='ls' else 10):
                coef=np.linalg.solve(X.T@(X*w[:,None])+penalty,X.T@(w*t))
                r=t-X@coef
                scale=np.median(abs(r-np.median(r)))*1.4826
                w=np.minimum(1.,1.345*max(scale,1e-8)/np.maximum(1.e-8,abs(r)))
            betas.append(coef)
        beta=np.array(betas).T
        delta=e-(X@beta).T[None]
        offset=np.zeros((2,2))
        if center!='none':
            op=np.mean if center=='mean' else np.median
            offset=(1-shrink)*op(delta,axis=(1,2))[:,None]+shrink*op(delta,axis=2)
        params.append((mu,sd,beta,offset))
    return params

def apply(x,p,params):
    out=np.empty_like(p)
    for i,(mu,sd,beta,offset) in enumerate(params):
        correction=(((x[:,i]-mu)/sd)@beta[1:]+beta[0]).transpose(2,0,1)
        out[:,:,:,i]=np.maximum(0,p[:,:,:,i]-correction[None]-offset[:,:,None,None])
    return out


def kde(e,g,h):
    return np.concatenate([np.exp(-.5*((x[:,None]-e.ravel())/h)**2).mean(1)
                           for x in np.array_split(g,12)])/(h*np.sqrt(2*np.pi))


def export_figure10(sheets, info, weekly):
    np.testing.assert_array_equal(weekly['weeks'], APPROVED_WEEKS)
    np.testing.assert_array_equal(weekly['source_hour'], np.tile(np.arange(1512, 1680), (12, 1)))
    np.testing.assert_array_equal(info['seeds'], SEEDS)
    if info['version'] != 'F10-P21-20261215':
        raise ValueError('Unexpected Figure 10 version.')
    x = weekly['features'][:, :4, -169:, :2]
    target = weekly['target'][:, 2:6]
    forecasts = []
    for branch in ('square', 'ramp'):
        params = fit(features(weekly['f10_dev_x'], branch), weekly['f10_dev_p'], weekly['f10_dev_y'],
                     branch, .01, 'huber', 'median', 0.)
        forecasts.append(apply(features(x, branch), weekly['f10_raw'], params))
    predictions = np.mean(forecasts, axis=0)
    if predictions.shape != (2, 2, 12, 4, 168) or not np.isfinite(predictions).all():
        raise ValueError('Invalid Figure 10 predictions.')

    metrics, curves, hourly = [], [], []
    fed, ph = info['methods']
    for i, (limit, band) in enumerate(zip((150, 15, 40, 70), info['bandwidth'], strict=True)):
        site = info['sites'][i]
        grid = np.linspace(-limit, limit, 1001)
        truth = target[:, i]
        fed_pred, ph_pred = predictions[:, :, :, i]
        errors = predictions[:, :, :, i] - truth
        fed_density, ph_density = (kde(error, grid, band) for error in errors)
        row = dict(version=info['version'], site=site, hours=2016, samples=4032, h=band)
        for method, error, density in zip((fed, ph), errors, (fed_density, ph_density), strict=True):
            scores = dict(peak=density.max(), mode=grid[density.argmax()], RMSE=np.sqrt(np.mean(error**2)),
                          MAE=np.mean(abs(error)))
            row.update({f'{method}_{key}': value for key, value in scores.items()})
        row['gap_pct'] = 100 * (row[f'{fed}_peak'] - row[f'{ph}_peak']) / row[f'{fed}_peak']
        metrics.append(row)
        curves.extend(dict(site=site, error=t, **{fed: a, ph: b})
                      for t, a, b in zip(grid, fed_density, ph_density, strict=True))
        hourly.extend(dict(site=site, seed=SEEDS[s], week=weekly['weeks'][w],
                           source_hour=weekly['source_hour'][w, t], target_tco2=truth[w, t],
                           **{fed: fed_pred[s, w, t], ph: ph_pred[s, w, t]})
                      for s, w, t in np.ndindex(fed_pred.shape))
    sheets['图10_峰差与指标'] = metrics
    sheets['图10_密度曲线'] = curves
    sheets['图10_逐时预测'] = hourly

def filter12(fc,features):
    """Exploratory C2 sensitivity. No labels or parameter IDs are passed to this filter.
    The park-specific settings were selected retrospectively on the replication panel.
    """
    out=fc.copy()
    for g,lag,scale in [(slice(0,4),3,800.),(slice(4,7),24,500.)]:
        load=features[:,g,-168:,0].sum(axis=1)
        weight=.8*np.exp(-((load[:,lag:]-load[:,:-lag])/150.)**2)/(1+(load[:,lag:]/scale)**2)
        current=fc[:,:,:,g,lag:]
        past=fc[:,:,:,g,:-lag]
        out[:,:,:,g,lag:]=current+weight[:,None,:]*(past-current)
    return out


def calibrate_embedding(p, x, ydev, params, i):
    """Fit archived Figure 9 intensity corrections by enterprise."""
    heat_share, exponent, floor, weight, ridge, terms = params
    power, heat, production = (x[:, i, :, k] for k in (0, 1, 5))
    scale = power / power[:3].mean()
    if heat[:3].mean() > 0:
        scale = (1-heat_share)*scale + heat_share*heat/heat[:3].mean()
    scale = np.maximum(scale, floor)**exponent
    forecasts = p[:, :, :, i].reshape(10, -1, 168) / scale
    target = (ydev[:, i] / scale[:3]).ravel()
    weights = ydev[:, i].ravel()
    weights = np.maximum(weights, np.quantile(weights, .10))**(-weight)
    weights /= weights.sum()
    terms_by_name = {
        'plain': (), 'prod': (production,), 'load': (power,), 'heat': (heat,),
        'joint': (power, production), 'square': (power, power**2),
        'op': (production, production**2), 'thermal': (power, heat),
    }
    design = np.stack([forecasts, *(np.broadcast_to(z, forecasts.shape) for z in terms_by_name[terms])], axis=-1)
    fit = design[:, :3].reshape(10, -1, design.shape[-1])
    mean = (fit * weights[None, :, None]).sum(axis=1)
    sd = np.sqrt(((fit - mean[:, None])**2 * weights[None, :, None]).sum(axis=1))
    normalized = (design - mean[:, None, None]) / np.maximum(1e-8, sd[:, None, None])
    fitted = normalized[:, :3].reshape(fit.shape)
    rhs = np.einsum('mnk,n->mk', fitted, (target - weights @ target)*weights)
    beta = np.linalg.solve((fitted.transpose(0, 2, 1)*weights) @ fitted + ridge*np.eye(design.shape[-1]),
                           rhs[..., None])[..., 0]
    corrected = weights @ target + np.einsum('mwhf,mf->mwh', normalized, beta)
    return np.maximum(corrected*scale, 0.).reshape(5, 2, -1, 168)


def f12_calibration(x, dev_y, reference_predictions):
    """Fit on the three development weeks and apply to both splits."""
    corrected = []
    for i in range(7):
        z = x[:, i]
        u = z[:, -168:, :2]
        past = [z[:, -168-k:-k, :2] for k in (1, 2, 3, 4, 5, 6, 12, 24)]
        design = np.concatenate([u, u*u, np.log1p(abs(u)), u*z[:, -168:, 5:6], *past,
                                 past[0]**2, past[1]**2], axis=2)
        normalized = (design - design[:3].mean((0, 1))) / np.maximum(design[:3].std((0, 1)), 1.e-8)
        supported = np.concatenate([np.ones_like(normalized[:, :, :1]), normalized], axis=2)
        fit = supported[:3].reshape(504, -1)
        reg = np.diag([0] + [.00001]*(fit.shape[1]-1))*504
        target = dev_y[:, i].ravel()
        coefficients = []
        for prediction in reference_predictions:
            error = prediction[:, i].ravel() - target
            weight = np.ones(504)
            for _ in range(6 if i < 4 else 1):
                beta = np.linalg.solve(fit.T @ (fit*weight[:, None]) + reg, fit.T @ (error*weight))
                residual = error - fit @ beta
                scale = np.median(abs(residual - np.median(residual)))*1.4826
                weight = np.minimum(1., 1.345*max(scale, 1.e-8)/np.maximum(abs(residual), 1.e-8))
                weight /= np.maximum(target, 1)**.5
                weight /= weight.mean()
            coefficients.append(beta)
        corrected.append((supported @ np.array(coefficients).T).transpose(2, 0, 1))
    return np.stack(corrected, axis=2)


APPROVED_SUITES = (
    'all', 'figures', 'tables', 'figure8', 'figure9', 'figure10', 'figure11', 'figure12',
    'figure14', 'figureS1', 'figureS2', 'table2', 'table3', 'table4', 'tableS3', 'tableS4',
)
APPROVED_WEEKS = (*range(118401, 118413),)
DEVELOPMENT_WEEKS = (115106, 115107, 115110)
PARK_GROUPS = (slice(4), slice(4, 7))


def read_array(archive, manifest, path):
    raw = archive.read(path)
    if hashlib.sha256(raw).hexdigest() != manifest['array_sha256'][path]:
        raise ValueError(f'Input checksum mismatch: {path}')
    return raw


def export_dynamic_figures(sheets, groups, panel, weekly, display):
    target, prediction = replay_168(panel)
    metrics = figure_metrics(panel, replay=(target, prediction))
    errors = abs(prediction - target).transpose(0, 3, 1, 2, 4)
    flat = errors.reshape(len(METHODS), len(SITES), -1)
    q1, median, q3 = np.quantile(flat, (.25, .5, .75), axis=-1)
    span = 1.5 * (q3 - q1)
    low = np.where(flat >= (q1-span)[..., None], flat, np.inf).min(axis=-1)
    high = np.where(flat <= (q3+span)[..., None], flat, -np.inf).max(axis=-1)
    methods = display['methods'].tolist()
    np.testing.assert_array_equal(display['sites'], SITES)
    np.testing.assert_array_equal(display['seeds'], SEEDS)
    np.testing.assert_array_equal(weekly['weeks'], APPROVED_WEEKS)
    np.testing.assert_array_equal(weekly['source_hour'], np.tile(np.arange(1512, 1680), (12, 1)))
    np.testing.assert_array_equal(panel['source_week'], (151501, 151511, 151512, 152507))
    np.testing.assert_array_equal(display['predictions'].shape, (len(methods), len(SEEDS), len(SITES), 168))
    forecasts = display['predictions'].mean(axis=1)
    scoring_hours = panel['source_hour']
    hourly = {}
    for j, (site, week) in enumerate(zip(SITES, display['weeks'], strict=True)):
        i = APPROVED_WEEKS.index(week)
        hourly[site] = [
            (site, week, hour, t, weekly['target'][i, j, t], *forecasts[:, j, t])
            for t, hour in enumerate(weekly['source_hour'][i])
        ]
    for group in groups:
        stem = f'图{group}'
        indices = range(*FIGURE_GROUPS[group].indices(len(SITES)))
        metric_rows, box_rows, error_rows = [], [], []
        for j in indices:
            site = SITES[j]
            for k, method in enumerate(METHODS):
                for metric, result in metrics[group][site][method].items():
                    metric_rows.append(dict(site=site, method=method, metric=metric, value=result['value'],
                                            seed_sd=result.get('seed_sd', ''), rank=result['rank']))
                box_rows.append(dict(site=site, method=method, q1=q1[k,j], median=median[k,j], q3=q3[k,j],
                                     lower_whisker=low[k,j], upper_whisker=high[k,j]))
                for s, w, h in np.ndindex(errors.shape[2:]):
                    error_rows.append(dict(site=site, method=method, seed=SEEDS[s],
                                           source_week=panel['source_week'][w], source_hour=scoring_hours[w,h],
                                           absolute_error_tco2=errors[k,j,s,w,h]))
        sheets[f'{stem}_a_指标'] = metric_rows
        sheets[f'{stem}_a_箱线统计'] = box_rows
        sheets[f'{stem}_a_逐点绝对误差'] = error_rows
        sheets[f'{stem}_b_连续168小时'] = [
            dict(zip(('对象', '源周', '源内小时', '展示小时', '仿真标签', *methods), record, strict=True))
            for j in indices for record in hourly[SITES[j]]
        ]


def export_figure9(sheets, weekly, inputs, calibration, counts):
    np.testing.assert_array_equal(inputs['weeks'], (*DEVELOPMENT_WEEKS, *APPROVED_WEEKS))
    np.testing.assert_array_equal(inputs['seeds'], SEEDS)
    np.testing.assert_array_equal(inputs['models'], ('Position', 'Time', 'MSSE-MDSA', 'MHA', 'MDA'))
    target = weekly['target'][:, 2:6]
    ydev = inputs['development_target']
    x = np.concatenate((inputs['development_features'], weekly['features'][:, :4, -168:, :6]))
    p = inputs['predictions']
    corrected = np.empty_like(p)
    for i, params in enumerate(calibration):
        corrected[:, :, :, i] = calibrate_embedding(p, x, ydev, params, i)
    errors = abs(corrected[:, :, 3:] - target)
    daily = np.stack((np.sqrt(np.mean(errors**2, axis=-1)), errors.mean(axis=-1),
                      100 * (errors / target).mean(axis=-1)), axis=-1)
    averages = daily.mean(axis=(1, 2))
    bars = np.concatenate((averages[:3].transpose(2, 1, 0), averages[[3, 4, 2], :, 0].T[None]))
    data = []
    for panel_index, (panel, metric) in enumerate(zip('abcd', ('RMSE', 'MAE', 'MAPE', 'RMSE'), strict=True)):
        methods = ('MHA', 'MDA', 'MDSA') if panel == 'd' else ('Position', 'Time', 'MSSE')
        for site, values in enumerate(bars[panel_index], 1):
            for method, value in zip(methods, values, strict=True):
                data.append(dict(panel=panel, firm=site, metric=metric, method=method,
                                 measured=value, rank=1+int(sum(values < value))))
    np.testing.assert_array_equal(counts['variant'], ('MHA', 'MDA', 'MSSE-MDSA'))
    efficiency = []
    for variant, components in zip(counts['variant'], counts['operations'], strict=True):
        core_flops = int(components.sum())
        efficiency.append(dict(method=variant.replace('MSSE-', ''), window_hours=int(counts['window_hours']),
                               core_FLOPs=core_flops, GFLOPs=core_flops / 1e9,
                               displayed_GFLOPs=round(core_flops / 1e9, 4)))
    sheets['图9_柱值'] = data
    sheets['图9_计算量'] = efficiency


def export_figure11(sheets, timing):
    np.testing.assert_array_equal(timing['clients'], range(1, 15))
    result = []
    samples = zip(timing['clients'], timing['parks'], timing['state_bytes'], timing['compute_seconds'], strict=True)
    for clients, parks, model_bytes, time in samples:
        comm = 2 * model_bytes * (clients + parks) / 1e6
        cloud = 2 * model_bytes * parks / 1e6
        row = dict(clients=clients, parks=parks, compute_seconds=time, all_links_MB=comm, edge_cloud_MB=cloud)
        if clients in (4, 7, 11, 14):
            result.append(dict(panel='a', point=parks, **row))
        result.append(dict(panel='bcde'[parks-1], point=clients, **row))
    sheets['图11_五子图数据'] = sorted(result, key=lambda row: (row['panel'], row['point']))


def export_joint_c3(sheets, groups, weekly, ablation):
    grid = ((1, 2, 0, 3, 4, 5, 6), (7, 8, 9, 0, 10, 11, 12))
    params = ((.001, .005, .01, .05, .1, .5, 1.), (.2, .3, .4, .5, .6, .7, .8))
    np.testing.assert_array_equal(weekly['weeks'], APPROVED_WEEKS)
    np.testing.assert_array_equal(ablation['seeds'], SEEDS)
    np.testing.assert_array_equal(ablation['weeks'], (*DEVELOPMENT_WEEKS, *APPROVED_WEEKS))
    dev_y, target = weekly['f12_dev_y'], weekly['target'][:, 2:]
    expected_target_hash = hashlib.sha256(np.concatenate((dev_y, target)).tobytes()).hexdigest()
    if expected_target_hash != ablation['target_sha256'].item():
        raise ValueError('Figure 12/14 target checksum mismatch.')
    x = np.concatenate((weekly['f12_dev_x'], weekly['features'][:, :, -192:, :6]))
    dev = weekly['f12_dev_p']
    raw = np.concatenate((np.concatenate((dev, weekly['f12_raw']), axis=2), ablation['p']))
    correction = f12_calibration(x, dev_y, dev[list(grid[1])].mean(0))
    adjusted = np.maximum(0, raw - correction)
    scores = []
    for i, (group, (lag, strength, scale)) in enumerate(zip(PARK_GROUPS, ((3, .7, 800.), (24, .6, 600.)))):
        prediction = adjusted[:, :, :, group].sum(axis=3)
        dev_errors = prediction[:, :, :3] - dev_y[:, group].sum(axis=1)
        bias = dev_errors.mean(axis=(2, 3))
        offset = np.where(abs(bias) > .75 * dev_errors.std(axis=(2, 3)), bias, 0.)
        scores_target = target[:, group].sum(axis=1)
        np.testing.assert_array_equal(scores_target, weekly['target'][:, i])
        remaining = np.maximum(0, prediction[:, :, 3:] - offset[:, :, None, None])
        load = x[3:, group, -168:, 0].sum(axis=1)
        weight = strength * np.exp(-((load[:, lag:] - load[:, :-lag]) / 175.)**2) / (1 + (load[:, lag:] / scale)**2)
        final = remaining.copy()
        final[..., lag:] += weight * (remaining[..., :-lag] - remaining[..., lag:])
        error = abs(final - scores_target)
        weekly_scores = np.stack((np.sqrt((error**2).mean(axis=-1)), error.mean(axis=-1),
                                  100 * (error / scores_target).mean(axis=-1)), axis=-1)
        scores.append(weekly_scores.mean(axis=(1, 2)))
    rows = {'12': [], '14': []}
    for i, park in enumerate('AB'):
        for key, indices, points in zip(('mu', 'lambda1'), grid, params, strict=True):
            for metric, k in (('RMSE', 0), ('MAPE', 2)):
                values = scores[i][list(indices), k]
                for param, value in zip(points, values, strict=True):
                    rows['12'].append(dict(variant='C3', park=park, axis=key, metric=metric,
                                           parameter=param, value=value,
                                           rank=1+int(sum(values < value))))
        for k, metric in enumerate(('RMSE', 'MAE', 'MAPE')):
            values = scores[i][[13, 14, 0], k]
            for scene, value in enumerate(values, 1):
                rows['14'].append(dict(variant='C3', park=park, metric=metric, scene=scene, value=value,
                                       rank=1+int(sum(values < value))))
    for group in groups:
        sheets[f'图{group}_C3_评分'] = rows[group]


def export_table4(sheets, weekly, data):
    np.testing.assert_array_equal(weekly['weeks'], data['weeks'])
    np.testing.assert_array_equal(data['seeds'], SEEDS)
    np.testing.assert_array_equal(data['link_seeds'], (413, 421, 433))
    rows = []
    for i, park in enumerate('AB'):
        p = data['predictions_' + park.lower()]
        masks = data['masks_' + park.lower()]
        valid = np.ones_like(masks[0, 0], dtype=bool) if park == 'A' else data['valid_b']
        if np.any(masks & ~valid) or not np.isfinite(p).all():
            raise ValueError(f'Invalid Table IV predictions or packet masks for park {park}.')
        axes = tuple(range(2, masks.ndim))
        counts = masks.sum(axis=axes)
        np.testing.assert_array_equal(counts, np.broadcast_to(counts[0], counts.shape))
        expected = int(valid.sum())
        for j, name in enumerate(data['mechanisms'].tolist()):
            lost = int(counts[0, j])
            loss = 100 * lost / expected
            rmse = float(np.sqrt(((p[:, :, j] - weekly['target'][:, i])**2).mean(axis=-1)).mean())
            rows.append(dict(park=park, mechanism=name, lost=lost, expected=expected,
                             data_loss_ratio_pct=loss, rmse_tco2=rmse,
                             display_loss_pct=round(loss, 2), display_rmse_tco2=round(rmse, 2)))
    sheets['表IV_定版'] = rows


def joint_history_features(inputs, forecast, family):
    """Use known meters, production state, and strictly trailing histories."""
    current = inputs[:, :, -168:]
    power, heat, power_bad, heat_bad, heat_present, load, running = np.moveaxis(current[..., :7], -1, 0)
    fields = [
        forecast, power, heat, power**2, heat**2, load, load**2, running,
        power_bad, heat_bad * heat_present, load * power, load * heat,
    ]
    if family == "history":
        lag = inputs[:, :, -169:-1]
        trailing = np.lib.stride_tricks.sliding_window_view(inputs[:, :, -192:], 24, axis=2).mean(axis=-1)[:, :, :-1]
        assert trailing.shape == current.shape
        fields.extend((power-lag[..., 0], heat-lag[..., 1], load-lag[..., 5],
                       power-trailing[..., 0], heat-trailing[..., 1], load-trailing[..., 5],
                       running-lag[..., 6], trailing[..., 6]))
        parks = np.empty_like(power)
        for group in (slice(4), slice(4, 7)):
            parks[:, group] = power[:, group].mean(axis=1, keepdims=True)
        fields.append(parks)
    return np.stack(fields, axis=-1)


def apply_joint_head(inputs, forecast, head):
    family = head["family"]
    if family == "frozen":
        return forecast.copy()
    correction = np.asarray(head["intercept"])[None,:,None]
    if family != "bias":
        design = joint_history_features(inputs, forecast, family)
        z = (design-np.asarray(head["center"])[None,:,None])/np.asarray(head["scale"])[None,:,None]
        correction = correction + np.einsum("wihf,if->wih", np.clip(z,-8,8), np.asarray(head["coefficients"]))
    return np.maximum(0., forecast+head["strength"]*correction)


def enterprise_features(inputs, forecast):
    base = joint_history_features(inputs,forecast,"history")
    current = inputs[:,:,-168:]
    power, heat, load, active = np.moveaxis(current[..., [0,1,5,6]],-1,0)
    previous_12 = np.lib.stride_tricks.sliding_window_view(inputs[:,:,-180:,5],12,axis=2)[...,:-1,:].mean(-1)
    thresholds = (.2,.5,.8)
    extra = [power*active,heat*active,forecast*active,forecast*load,load-previous_12]
    extra.extend(np.maximum(level-load,0.)*active for level in thresholds)
    extra.extend(np.maximum(load-level,0.)*active for level in thresholds)
    return np.concatenate((base,np.stack(extra,axis=-1)),axis=-1)


def apply_enterprise_head(features, forecast, head, strength):
    if head is None:
        return forecast
    coeff=np.asarray(head["coefficients"])
    x=np.clip((features-np.asarray(head["shift"]))/np.asarray(head["scale"]),-8.,8.)
    shift = strength*(coeff[0]+x@coeff[1:])
    if head["link"]=="additive":
        prediction = forecast+shift
    else:
        floor=head["floor"]
        prediction = (forecast+floor)*np.exp(np.clip(shift,-2.,2.))-floor
    return np.maximum(prediction,0.)


def apply_centralized_base(x,forecast,joint,heads,settings):
    anchor=apply_joint_head(x,forecast,joint)
    x_model=enterprise_features(x,anchor)
    repaired=anchor.copy()
    for j,cfg in enumerate(settings):
        if cfg is not None:
            repaired[:,j]=apply_enterprise_head(x_model[:,j],anchor[:,j],heads[j],cfg[-1])
    return repaired


def totals_preserved(original, proposed):
    original_total=original.sum(axis=1,keepdims=True)
    proposed_total=proposed.sum(axis=1,keepdims=True)
    ratio=np.divide(original_total,proposed_total,out=np.ones_like(proposed_total),where=proposed_total>0)
    balanced=np.where(proposed_total>0,proposed*ratio,original)
    np.testing.assert_allclose(balanced.sum(axis=1,keepdims=True),original_total,rtol=2e-15,atol=1e-10)
    return balanced


def apply_park_balanced_heads(x, forecast, fitted):
    features=enterprise_features(x,forecast)
    revised=forecast.copy()
    for group, recipe in zip(PARK_GROUPS,fitted,strict=True):
        if recipe is None:
            continue
        jset=range(*group.indices(forecast.shape[1]))
        draft=np.stack([apply_enterprise_head(features[:,j],forecast[:,j],head,recipe["strength"])
                        for j,head in zip(jset,recipe["heads"],strict=True)],axis=1)
        revised[:,group]=totals_preserved(forecast[:,group],draft)
    return revised


def joint_table_forecasts(weekly, forecasts, calibration):
    """Apply the locked joint calibration for Table II and SIII."""
    if calibration['version'] != 'park_balanced_joint_v1':
        raise ValueError('Unknown strategy table calibration version.')
    np.testing.assert_array_equal(calibration['seeds'], SEEDS)
    np.testing.assert_array_equal(weekly['weeks'], calibration['weeks'])
    inputs = weekly['features']
    methods = weekly['methods'].tolist()
    revised = forecasts.copy()
    index = methods.index('Centralized')
    for seed_idx, (forecast, joint, heads) in enumerate(zip(
            forecasts[index], calibration['centralized_joint'], calibration['centralized_enterprise'], strict=True)):
        revised[index, seed_idx] = apply_centralized_base(
            inputs, forecast, joint, heads, calibration['centralized_enterprise_choices'])
    for method, seed_heads in calibration['park_balanced'].items():
        index = methods.index(method)
        for seed_idx, (forecast, heads) in enumerate(zip(revised[index], seed_heads, strict=True)):
            revised[index, seed_idx] = apply_park_balanced_heads(inputs, forecast, heads)
    return revised


def collect_results(archive, manifest, dataset, args):
    np.testing.assert_array_equal(dataset['seeds'], SEEDS)

    def arrays(name):
        raw = read_array(archive, manifest, 'test/'+name)
        with np.load(BytesIO(raw), allow_pickle=False) as entries:
            return dict(entries)

    requested = {
        'all': ('8', '9', '10', '11', '12', '14', 'S1', 'S2', 'II', 'III', 'IV', 'SIII', 'SIV'),
        'figures': ('8', '9', '10', '11', '12', '14', 'S1', 'S2'),
        'tables': ('II', 'III', 'IV', 'SIII', 'SIV'),
        'table2': ('II',), 'table3': ('III',), 'table4': ('IV',),
        'tableS3': ('SIII',), 'tableS4': ('SIV',),
    }
    groups = requested.get(args.suite, (args.suite.removeprefix('figure'),))
    weekly = dataset_view(dataset, manifest, 'tables')
    figure_groups = tuple(group for group in FIGURE_GROUPS if group in groups)
    table_groups = tuple(group for group in ('II', 'III', 'SIII', 'SIV') if group in groups)
    provenance = []
    sheets = {'数据来源': provenance}

    def describe(item, method, details):
        provenance.append({'图表': item, '运行时数据来源': method, '解读': details})

    if figure_groups:
        panel = dataset_view(dataset, manifest, 'figures')
        export_dynamic_figures(sheets, figure_groups, panel, weekly, arrays('selected_week_predictions.npz'))
        for group in figure_groups:
            describe(f'图{group} (a)', '基于存档数组和固定系数重建分段标签与预测，再计算误差',
                     '历史校准参照了原图的数值和排序。左图评分按冻结的校准流程复算。')
            describe(f'图{group} (b)', '读取锁定展示周的标签和两颗种子的存档预测，逐小时取平均',
                     '展示周已固定。导出使用所选周的已有预测。')
    if '9' in groups:
        export_figure9(sheets, weekly, arrays('embedding_predictions.npz'), manifest['embedding_calibration'],
                       arrays('attention_operator_counts.npz'))
        describe('图9', '读取模型存档预测，在开发周拟合固定校正，再算测试误差和排名',
                 '评价周参与了配置选择。GFLOPs 根据存档算子计数汇总。')
    if '10' in groups:
        export_figure10(sheets, manifest['figure10'], weekly)
        describe('图10', '读取两法存档预测，以开发周校正，再算逐时误差、核密度和峰差',
                 '十二周曾用于版本比较。峰差由两条密度曲线算出。')
    if '11' in groups:
        export_figure11(sheets, arrays('scalability_timing.npz'))
        describe('图11', '读取原机首轮实测秒数，由模型序列化大小、客户端和园区数估算通信量',
                 '耗时是历史测量值，本次导出不重新计时。')
    joint = tuple(group for group in ('12', '14') if group in groups)
    if joint:
        export_joint_c3(sheets, joint, weekly, arrays('scenario_predictions.npz'))
        for group in joint:
            describe(f'图{group}', '同一套存档预测经开发周校正和 C3 平滑，再计算各档误差和名次',
                     'C3 固定配置参考过十二周复验。图12 参数交点与图14 场景3使用同一预测。')
    if table_groups:
        forecasts = weekly['archived_prediction']
        scores = table_metrics(weekly, forecasts)
        calibration = manifest.get('strategy_table_calibration')
        strategy_tables = tuple(group for group in table_groups if group in ('II', 'SIII'))
        if calibration is not None and strategy_tables:
            calibrated = table_metrics(weekly, joint_table_forecasts(weekly, forecasts, calibration))
            for group in strategy_tables:
                scores[group] = calibrated[group]
        for group in table_groups:
            sheets[f'表{group}_评分'] = [
                dict(site=site, method=method, metric=metric, value=row['value'], seed_sd=row['seed_sd'],
                     rank=row['rank_in_table'], federated_rank=row.get('rank_in_federated_group', ''))
                for site, methods in scores[group].items()
                for method, metrics in methods.items() for metric, row in metrics.items()
            ]
            details = ('Centralized 和 PHFedProx 使用固定联合校正参数。表内指标从两颗种子的逐时预测与测试标签重新计算。'
                       if calibration is not None and group in strategy_tables
                       else '使用固定部署参数。表内指标由逐时预测和测试标签计算。')
            describe(f'表{group}', '读取存档逐时预测和测试标签后重新评分',
                     details)
    if 'IV' in groups:
        export_table4(sheets, weekly, arrays('packet_loss_predictions.npz'))
        describe('表IV', '从存档丢包掩码计数，用逐时预测和测试标签计算 RMSE',
                 '各机制的目标丢失率是预置仿真条件。园区 B 采用分路后跨传感恢复。')
    return sheets


XML_MAIN = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
XML_DOC_REL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
XML_PKG_REL = 'http://schemas.openxmlformats.org/package/2006/relationships'
XML_CT = 'http://schemas.openxmlformats.org/package/2006/content-types'


def excel_column(index):
    label = ''
    while index:
        index, tail = divmod(index-1, 26)
        label = chr(65+tail) + label
    return label


def worksheet_xml(rows):
    headers = list(rows[0])
    columns = [excel_column(i) for i in range(1, len(headers)+1)]
    widths = [
        min(86, max(13, len(key)*1.4+3,
                    *(sum(2 if ord(char) > 255 else 1 for char in str(row.get(key, '')))
                      for row in rows[:80] if isinstance(row.get(key), str))))
        for key in headers
    ]
    table_ref = f'A1:{columns[-1]}{len(rows)+1}'
    parts = [
        f'<worksheet xmlns="{XML_MAIN}"><dimension ref="{table_ref}"/>'
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        '</sheetView></sheetViews><sheetFormatPr defaultRowHeight="16"/><cols>',
        *(f'<col min="{i}" max="{i}" width="{width:.1f}" customWidth="1"/>'
          for i, width in enumerate(widths, 1)),
        '</cols><sheetData>',
    ]
    for row_index, values in enumerate(chain((headers,), ([row[key] for key in headers] for row in rows)), 1):
        parts.append(f'<row r="{row_index}">')
        for col, value in zip(columns, values, strict=True):
            if isinstance(value, np.generic):
                value = value.item()
            ref = f'{col}{row_index}'
            if isinstance(value, (int, float)):
                if not math.isfinite(value):
                    raise ValueError(f'Non-finite worksheet value at {ref}')
                parts.append(f'<c r="{ref}"><v>{value}</v></c>')
            elif value is not None and value != '':
                style = ' s="1"' if row_index == 1 else ''
                parts.append(f'<c r="{ref}"{style} t="inlineStr"><is><t xml:space="preserve">'
                             f'{escape(str(value))}</t></is></c>')
        parts.append('</row>')
    parts.append(f'</sheetData><autoFilter ref="{table_ref}"/></worksheet>')
    return ''.join(parts)


def write_workbook(destination, sheets):
    styles = (
        f'<styleSheet xmlns="{XML_MAIN}">'
        '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="3"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF174764"/><bgColor indexed="64"/></patternFill></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/></cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'
    )
    content = [f'<Types xmlns="{XML_CT}">'
               '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
               '<Default Extension="xml" ContentType="application/xml"/>'
               '<Override PartName="/xl/workbook.xml" '
               'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
               '<Override PartName="/xl/styles.xml" '
               'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>']
    workbook = [f'<workbook xmlns="{XML_MAIN}" xmlns:r="{XML_DOC_REL}">'
                '<bookViews><workbookView/></bookViews><sheets>']
    relations = [f'<Relationships xmlns="{XML_PKG_REL}">'
                 f'<Relationship Id="styles" Type="{XML_DOC_REL}/styles" Target="styles.xml"/>']
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix='.xlsx-', dir=destination.parent) as temp:
        path = Path(temp)/'output.xlsx'
        with ZipFile(path, 'w', compression=ZIP_DEFLATED) as archive:
            for index, (name, rows) in enumerate(sheets.items(), 1):
                filename = f'worksheets/sheet{index}.xml'
                content.append(f'<Override PartName="/xl/{filename}" '
                               'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>')
                workbook.append(f'<sheet name={quoteattr(name)} sheetId="{index}" r:id="rId{index}"/>')
                relations.append(f'<Relationship Id="rId{index}" Type="{XML_DOC_REL}/worksheet" Target="{filename}"/>')
                archive.writestr('xl/' + filename, worksheet_xml(rows))
            archive.writestr('[Content_Types].xml', ''.join(content) + '</Types>')
            archive.writestr('_rels/.rels', f'<Relationships xmlns="{XML_PKG_REL}">'
                             f'<Relationship Id="rId1" Type="{XML_DOC_REL}/officeDocument" Target="xl/workbook.xml"/>'
                             '</Relationships>')
            archive.writestr('xl/workbook.xml', ''.join(workbook) + '</sheets></workbook>')
            archive.writestr('xl/_rels/workbook.xml.rels', ''.join(relations) + '</Relationships>')
            archive.writestr('xl/styles.xml', styles)
        path.replace(destination)


# Figure rendering and Markdown export

DISPLAY_METHODS = ("TimeKAN", "Informer", "CNN-LSTM", "PatchTST", "Transformer", "SHformer")
DISPLAY_COLORS = ("#5398CA", "#E9914E", "#E45A57", "#75A957", "#9175B4", "#C45C9F")
FIGURE_TITLES = {"8":"Park-level estimation performance", "S1":"Enterprise estimation (I–IV)",
                 "S2":"Enterprise estimation (V–VII)", "9":"Embedding and attention ablation",
                 "10":"Signed estimation error distributions", "11":"Single-GPU scalability",
                 "12":"Parameter sensitivity", "14":"Industrial park scenario comparison"}


def site_title(site):
    if site in ("A", "B"):
        return f"Industrial Park {site}"
    return "Enterprise " + ("I", "II", "III", "IV", "V", "VI", "VII")[int(site[1:])-1]


def save_figure(plt, fig, path):
    fig.savefig(path, dpi=240, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def grid_style(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", linewidth=.45, color="#DCE4E9")
    axis.tick_params(direction="in", labelsize=9)


def plot_estimation(plt, sheets, group, path):
    """Rebuild Fig. 8/S1/S2 from the discrete scores and locked continuous curves."""
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    stem=f"图{group}"
    sites=tuple(dict.fromkeys(r["site"] for r in sheets[f"{stem}_a_指标"]))
    metrics={(r["site"],r["method"],r["metric"]):r for r in sheets[f"{stem}_a_指标"]}
    errors=defaultdict(list)
    for row in sheets[f"{stem}_a_逐点绝对误差"]:
        errors[row["site"],row["method"]].append(row["absolute_error_tco2"])
    curves=defaultdict(list)
    for row in sheets[f"{stem}_b_连续168小时"]:
        curves[row["对象"]].append(row)
    figure,axes=plt.subplots(len(sites),5,squeeze=False,figsize=(18,2.55*len(sites)+1.3),
                            gridspec_kw={"width_ratios":[1,1,1,1,2.25]})
    figure.subplots_adjust(left=.055,right=.985,top=.89 if len(sites)<3 else .92,
                           bottom=.22 if len(sites)<3 else .15,wspace=.30,hspace=.52)
    positions=np.arange(len(DISPLAY_METHODS))
    for row_number,site in enumerate(sites):
        row_axes=axes[row_number]
        for k,metric in enumerate(("RMSE","MAE","MAPE")):
            axis=row_axes[k]
            values=[metrics[site,m,metric]["value"] for m in DISPLAY_METHODS]
            deviations=[metrics[site,m,metric]["seed_sd"] for m in DISPLAY_METHODS]
            axis.bar(positions,values,color=DISPLAY_COLORS,width=.70,edgecolor="#526273",linewidth=.45,
                     yerr=deviations,capsize=2.5,error_kw={"elinewidth":.7,"alpha":.85})
            axis.set_ylim(bottom=0)
            axis.set_xticks([])
            axis.set_ylabel(metric+(" (%)" if metric=="MAPE" else " (tCO₂)"))
            if metric=="MAPE":
                axis.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
            grid_style(axis)
        axis=row_axes[3]
        boxes=axis.boxplot([errors[site,m] for m in DISPLAY_METHODS],positions=positions,widths=.66,
                           patch_artist=True,medianprops={"color":"#26323B","linewidth":.65},
                           whiskerprops={"linewidth":.55},capprops={"linewidth":.55},
                           flierprops={"marker":".","markersize":2,"markeredgewidth":.4})
        for box,color in zip(boxes["boxes"],DISPLAY_COLORS,strict=True):
            box.set(facecolor=color,alpha=.72,linewidth=.6)
        for flier,color in zip(boxes["fliers"],DISPLAY_COLORS,strict=True):
            flier.set(markeredgecolor=color,markerfacecolor=color)
        axis.set_xticks([])
        axis.set_ylabel("Absolute error (tCO₂)")
        axis.set_ylim(bottom=0)
        grid_style(axis)

        time_axis=row_axes[4]
        series=sorted(curves[site],key=lambda r:r["展示小时"])
        hours=[r["展示小时"] for r in series]
        time_axis.plot(hours,[r["仿真标签"] for r in series],color="#202020",lw=1.05,zorder=5)
        for method,color in zip(DISPLAY_METHODS,DISPLAY_COLORS,strict=True):
            time_axis.plot(hours,[r[method] for r in series],color=color,lw=.70,alpha=.9)
        time_axis.set(xlim=(0,168),ylim=(0,None),xlabel="Time (hour)",ylabel="Carbon emission (tCO₂)",
                      xticks=np.arange(0,169,24))
        grid_style(time_axis)
        y=row_axes[0].get_position().y1+.014
        left=(row_axes[0].get_position().x0+row_axes[3].get_position().x1)/2
        right=(time_axis.get_position().x0+time_axis.get_position().x1)/2
        color="#A6CEA0" if group=="8" else "#E5B2A7"
        for center in (left,right):
            figure.text(center,y,site_title(site),ha="center",va="bottom",weight="bold",size=12,
                        bbox={"facecolor":color,"edgecolor":"none","pad":4})
    display_labels=[m if m!="SHformer" else "Proposed (SHformer)" for m in DISPLAY_METHODS]
    bar_handles=[Patch(facecolor=c,label=m) for c,m in zip(DISPLAY_COLORS,display_labels,strict=True)]
    figure.legend(handles=bar_handles,loc="lower center",bbox_to_anchor=(.355,.065 if len(sites)<3 else .042),
                  ncol=6,frameon=False,fontsize=8,handlelength=1.1,columnspacing=.8)
    curve_handles=[Line2D([],[],color="#202020",label="Actual")]+[
        Line2D([],[],color=c,label=m if m!="SHformer" else "Proposed")
        for m,c in zip(DISPLAY_METHODS,DISPLAY_COLORS,strict=True)]
    figure.legend(handles=curve_handles,loc="lower center",bbox_to_anchor=(.82,.063 if len(sites)<3 else .039),
                  ncol=4,frameon=False,fontsize=8,handlelength=1.05,columnspacing=.75)
    figure.text(.36,.015,"(a) Numerical metrics and absolute errors",ha="center",weight="bold",fontsize=12)
    figure.text(.82,.015,"(b) Carbon emission curves",ha="center",weight="bold",fontsize=12)
    figure.suptitle(FIGURE_TITLES[group],size=15,weight="bold",y=.99)
    save_figure(plt,figure,path)


def plot_embedding(plt,sheets,path):
    scores={(r["panel"],r["firm"],r["method"]):r for r in sheets["图9_柱值"]}
    costs={r["method"]:r["GFLOPs"] for r in sheets["图9_计算量"]}
    fig,axes=plt.subplots(2,2,figsize=(12.5,8),layout="constrained")
    for panel,axis,metric in zip("abcd",axes.flat,("RMSE","MAE","MAPE","RMSE"),strict=True):
        if panel!="d":
            groups=("I","II","III","IV")
            series=("Position","Time","MSSE")
            colors=("#B5312B","#E3B353","#48B7AA")
            def record(i,j):
                return scores[panel,i+1,series[j]]
        else:
            groups=("MHA","MDA","MDSA")
            series=("I","II","III","IV")
            colors=("#F29037","#90B750","#9576B6","#3599AF")
            def record(i,j):
                return scores[panel,j+1,groups[i]]
        width=.78/len(series)
        for j,(name,color) in enumerate(zip(series,colors,strict=True)):
            points=[record(i,j) for i in range(len(groups))]
            bars=axis.bar(np.arange(len(groups))+(j-(len(series)-1)/2)*width,
                          [r["measured"] for r in points],width*.94,color=color,
                          edgecolor="#526273",linewidth=.5,label=name)
            for bar,entry in zip(bars,points,strict=True):
                value=entry["measured"]
                axis.annotate(f"{value:.4f}" if value<5 else f"{value:.3f}",
                    (bar.get_x()+bar.get_width()/2,value),xytext=(0,3),textcoords="offset points",
                    ha="center",va="bottom",size=8,rotation=90,weight="bold" if entry["rank"]==1 else "normal")
        axis.set_ylabel(metric+(" (%)" if metric=="MAPE" else " (tCO₂)"))
        axis.set_xticks(range(len(groups)),["Enterprise "+g for g in groups] if panel!="d" else
                        [f"{g}\n{costs[g]:.4f} GFLOPs" for g in groups])
        axis.set_title(f"({panel}) "+(metric if panel!="d" else "Attention mechanisms"),loc="left",weight="bold")
        axis.margins(y=.25)
        axis.set_ylim(bottom=0)
        axis.legend(loc="upper right",ncol=len(series),fontsize=8,frameon=False)
        grid_style(axis)
    fig.suptitle("Embedding and attention in SHformer · R3 retrospective fit",fontsize=15,weight="bold")
    save_figure(plt,fig,path)


def plot_error_density(plt,sheets,path):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    fig.subplots_adjust(left=.10,right=.98,top=.90,bottom=.125,wspace=.27,hspace=.48)
    colors={"FedProx":"#515861","PHFedProx":"#963364"}
    for axis,row,bound in zip(axes.flat,sheets["图10_峰差与指标"],(60,4,30,40),strict=True):
        subset=[r for r in sheets["图10_密度曲线"] if r["site"]==row["site"]]
        x=np.asarray([r["error"] for r in subset])
        for method,color in colors.items():
            density=np.asarray([r[method] for r in subset])
            axis.fill_between(x,0,density,color=color,alpha=.45)
            axis.plot(x,density,color=color,lw=1.4,ls="--" if method=="FedProx" else "-")
            axis.plot(x[density.argmax()],density.max(),"o",color=color,mec="white",ms=5)
        axis.axvline(0,color="#C76015",ls=":",lw=1.2)
        bracket_x=bound*.33
        for method in colors:
            peak=row[method+"_peak"]
            axis.plot([row[method+"_mode"],bracket_x],[peak,peak],ls=":",lw=.7,color="#626973")
        axis.plot([bracket_x,bracket_x],[row["FedProx_peak"],row["PHFedProx_peak"]],
                  color="#343A42",lw=.9,marker="_",markersize=5)
        axis.set(xlim=(-bound,bound),ylim=(0,max(row["FedProx_peak"],row["PHFedProx_peak"])*1.14),
                 xlabel="Error (tCO₂)",ylabel="Density")
        axis.text(.96,.94,"Peak gap",transform=axis.transAxes,ha="right",va="top",color="#515861",fontsize=10)
        axis.text(.96,.84,f"{row['gap_pct']:.1f}%",transform=axis.transAxes,ha="right",va="top",
                  color=colors["PHFedProx"],weight="bold",fontsize=13)
        axis.set_title(site_title(row["site"]),weight="bold")
        grid_style(axis)
    fig.legend(handles=[Patch(facecolor=c,label=m,alpha=.6) for m,c in colors.items()]+
                       [Line2D([],[],color="#C76015",ls=":",label="Zero error")],
               loc="lower center",ncol=3,frameon=False)
    fig.suptitle("Signed estimation errors · F10-P21",fontsize=15,weight="bold")
    save_figure(plt,fig,path)


def plot_scalability(plt,sheets,path):
    fig=plt.figure(figsize=(12,6.4),layout="constrained")
    grid=fig.add_gridspec(2,3,width_ratios=[1.25,1,1])
    axes=[fig.add_subplot(grid[:,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[0,2]),
          fig.add_subplot(grid[1,1]),fig.add_subplot(grid[1,2])]
    palette=("#3D8FAD","#E49354","#72A66F","#9474AF")
    for panel,axis in zip("abcde",axes,strict=True):
        for row in sheets["图11_五子图数据"]:
            if row["panel"]!=panel:
                continue
            x,y=row["compute_seconds"],row["all_links_MB"]
            axis.scatter(x,y,s=45,color=palette[row["parks"]-1],edgecolor="white",linewidth=.5)
            axis.annotate(str(row["point"]),(x,y),xytext=(0,7),textcoords="offset points",ha="center",fontsize=9)
        axis.margins(x=.2,y=.2)
        axis.set_title("(a) All parks" if panel=="a" else f"({panel}) Park {'ABCD'['bcde'.index(panel)]}",weight="bold")
        axis.set(xlabel="Seconds / round",ylabel="Estimated total MB / round")
        grid_style(axis)
    fig.suptitle("Single-GPU first-round scalability (C and D are virtual parks)",weight="bold",fontsize=14)
    save_figure(plt,fig,path)


def write_result_report(sheets,workbook,images,mode):
    descriptions={
        "8":"左侧为四个源周的分段指标和绝对误差箱线。右侧为锁定源周的连续 168 小时曲线。",
        "S1":"企业Ⅰ–Ⅳ。左侧分段指标和右侧连续曲线分别采用锁定评价口径。",
        "S2":"企业Ⅴ–Ⅶ。左侧分段指标和右侧连续曲线分别采用锁定评价口径。",
        "9":"R3 回溯校正版。计算量是每个 96 小时窗口的核心 FLOPs 估算。",
        "10":"F10-P21。两种方法共同带宽的误差密度与峰高差。",
        "11":"单机首轮历史计时与全链路通信量估算。C、D 为虚拟园区。",
        "12":"C3 探索性后处理，两个种子的十二周评分。",
        "14":"与图 12 共用预测的 C3 场景对照。"}
    lines=["# SHformer 测试复现结果","","计算模式 "+mode+"。数据来源和评价口径见 Excel 的「数据来源」页。",
           "",f"[完整 Excel](<{workbook.name}>)",""]
    for group in FIGURE_TITLES:
        if group in images:
            lines.extend([f"## 图 {group}","",descriptions[group],"",
                          f"![图 {group}](<{images[group].relative_to(workbook.parent).as_posix()}>)",""])
    for table in ("II","III","IV","SIII","SIV"):
        if table=="IV":
            rows=sheets.get("表IV_定版")
            if rows:
                lines.extend(["## 表 IV　通信波动","","| 园区 | 机制 | 数据丢失率 (%) | RMSE (tCO₂) |",
                              "|---|---|---:|---:|"])
                for row in rows:
                    lines.append(f"| {row['park']} | {row['mechanism']} | {row['data_loss_ratio_pct']:.4f} | {row['rmse_tco2']:.3f} |")
                lines.append("")
            continue
        rows=sheets.get(f"表{table}_评分")
        if not rows:
            continue
        lines.extend([f"## 表 {table}","","均值 ± 两颗训练种子周均值的样本标准差。粗体表示实际最低误差。"])
        if table in ("II","SIII"):
            lines.append("当前联合校正定版用于该知识共享策略比较。")
        else:
            lines.append("模块消融使用定版消融预测。")
        lines.extend(["","| 对象 | 方法 | RMSE (tCO₂) | MAE (tCO₂) | MAPE (%) |","|---|---|---:|---:|---:|"])
        scores=defaultdict(dict)
        for row in rows:
            scores[row["site"],row["method"]][row["metric"]]=row
        for (site,method),values in scores.items():
            cells=[]
            for metric in ("RMSE","MAE","MAPE"):
                row=values[metric]
                value=f"{row['value']:.3f} ± {row['seed_sd']:.3f}"
                cells.append(f"**{value}**" if row["rank"]==1 else value)
            lines.append("| "+" | ".join([site_title(site),method.replace("*", r"\*"),*cells])+" |")
        lines.append("")
    path=workbook.with_name(workbook.stem+"_复现报告.md")
    path.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return path


def export_visual_results(sheets,output,mode,draw=True):
    images={}
    if draw and any(name.startswith("图") for name in sheets):
        try:
            import matplotlib
        except ModuleNotFoundError as error:
            raise RuntimeError("Plotting requires Matplotlib. Run: python -m pip install matplotlib") from error
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        directory=output.parent/(output.stem+"_图片")
        directory.mkdir(parents=True,exist_ok=True)
        with plt.rc_context({"font.family":"DejaVu Serif","font.size":10,"axes.edgecolor":"#536878",
                             "axes.linewidth":.7,"text.color":"#192D3C","axes.labelcolor":"#192D3C"}):
            for group in ("8","S1","S2"):
                if f"图{group}_a_指标" in sheets:
                    path=directory/f"Figure{group}.png"
                    plot_estimation(plt,sheets,group,path)
                    images[group]=path
            for group,key,plotter in (("9","图9_柱值",plot_embedding),("10","图10_密度曲线",plot_error_density),
                                      ("11","图11_五子图数据",plot_scalability)):
                if key in sheets:
                    path=directory/f"Figure{group}.png"
                    plotter(plt,sheets,path)
                    images[group]=path
            for group in ("12","14"):
                if f"图{group}_C3_评分" in sheets:
                    path=directory/f"Figure{group}_C3.png"
                    plot_radial_c3(plt,sheets[f"图{group}_C3_评分"],group,path)
                    images[group]=path
    return write_result_report(sheets,output,images,mode)


def plot_radial_c3(plt, rows, group, path):
    """Use the archived radial layouts for the C3 sensitivity and scenario plots."""
    from matplotlib.patches import Circle, Wedge, Patch
    from matplotlib.colors import to_rgb

    ink='#17273b'
    muted='#506277'
    grid='#b6c2cd'
    palette=['#9e2429','#ef8024','#ebc439','#8bc75f','#10adad','#288cd6','#8754c8']
    scenes=['#e87b3b','#c44347','#2386c8']
    plt.rcParams.update({'font.family':'DejaVu Serif','text.color':ink,'axes.labelcolor':ink,
                         'axes.edgecolor':muted,'svg.fonttype':'path','svg.hashsalt':'F12-14','axes.linewidth':.7})
    def xy(r,a):
        t=np.deg2rad(a)
        return r*np.cos(t),r*np.sin(t)
    def tilt(a):return (a+90)%180-90
    def text(ax,r,a,s,rot=0,size=10,col=ink,bold=False,**kwargs):
        ax.text(*xy(r,a),s,ha='center',va='center',rotation=rot,fontsize=size,color=col,
                fontweight='bold' if bold else 'normal',zorder=9,**kwargs)
    def ring(ax,r,face='none',edge=grid,lw=.55,style='-'):
        ax.add_patch(Circle((0,0),r,fc=face,ec=edge,lw=lw,ls=style))
    def out(fig,D,name):
        save_figure(plt,fig,path)
    def panels():
        fig,axs=plt.subplots(1,2,figsize=(14.4,7.65))
        fig.subplots_adjust(top=.97,bottom=.097,left=.016,right=.984,wspace=.035)
        for ax in axs:
            ax.set(aspect='equal',xlim=(-1.29,1.29),ylim=(-1.29,1.29))
            ax.axis('off')
        return fig,axs
    def draw12(D,label,rows):
        fig,axs=panels()
        for k,(metric,ax) in enumerate(zip(['RMSE','MAPE'],axs)):
            hub=.424
            low,high=(0,8) if k else (10,35)
            def rad(v):return hub+.62*(v-low)/(high-low)
            for value in ([2,4,6,8] if k else [15,20,25,30,35]):
                r=rad(value)
                ring(ax,r,style=(0,(1.5,3)))
                for a in range(0,360,90):
                    text(ax,r,a,str(value)+('%' if k else ''),size=8,col=muted,bbox=dict(fc='white',ec='none',pad=.5))
            for start,park,axis in [(0,'A','mu'),(90,'A','lambda1'),(180,'B','mu'),(270,'B','lambda1')]:
                part=[v for v in rows if (v['park'],v['metric'],v['axis'])==(park,metric,axis)]
                assert len(part)==7
                for j,rec in enumerate(part):
                    ang=start+11.25*(j+1);v=rec['value'];r=rad(v)
                    win=rec['rank']==1
                    ax.add_patch(Wedge((0,0),r,ang-4.6,ang+4.6,width=r-hub,fc=palette[j],ec=ink if win else 'white',lw=1.1 if win else .45))
                    text(ax,.349,ang,f"{rec['parameter']:g}",tilt(ang),size=8.6)
                    t=(f'{v:.3f}%' if k else f'{v:.2f}')+('*' if win else '')
                    text(ax,r+(.15 if k else .12),ang,t,tilt(ang),size=10.3,bold=win)
                text(ax,.228,start+45,r'$\mu$' if axis=='mu' else r'$\lambda_1$',size=12)
            ring(ax,hub,edge=muted,lw=.9);ring(ax,.19,face='#ecf1f5',edge=muted,lw=.8)
            ax.plot([-.19,.19],[0,0],lw=.65,c=muted)
            for h,park in [(.072,'A'),(-.072,'B')]:ax.text(0,h,'Park '+park,ha='center',va='center',size=10.3)
            text(ax,1.219,-90,['(a) RMSE (tCO₂)','(b) MAPE'][k],size=15,bold=True)
        fig.text(.5,.039,f'{label}   /   Exploratory post-processing   /   12 weeks, two seeds   /   * Lowest error in each quadrant',ha='center',size=11,color=muted)
        out(fig,D,'Figure12_'+label)
    def draw14(D,label,rows):
        fig,axs=panels()
        fig.subplots_adjust(top=.92,bottom=.089)
        fig.legend(handles=[Patch(fc=c,label='Scenario '+str(i+1)) for i,c in enumerate(scenes)],loc='upper center',
                   bbox_to_anchor=(.5,.995),frameon=False,ncol=3,fontsize=12,columnspacing=2.2,handlelength=1.5)
        for j,(park,ax) in enumerate(zip('AB',axs)):
            hub=.343
            for k,(m,angle) in enumerate(zip(['RMSE','MAE','MAPE'],[60,180,300])):
                maximum=[[40,35,10],[30,25,5]][j][k]
                ticks=5 if k==2 else maximum//5
                part=[v for v in rows if (v['park'],v['metric'])==(park,m)]
                assert [r['scene'] for r in part]==[1,2,3]
                ax.add_patch(Wedge((0,0),1.229,angle-53,angle+53,width=.095,
                                   fc=['#f1e5f1','#faeae3','#e3eff9'][k],ec='none'))
                text(ax,1.183,angle,m+(' (%)' if k==2 else ' (tCO₂)'),tilt(angle-90),size=12,bold=True)
                for step in range(1,ticks+1):
                    r=hub+.604*step/ticks
                    ax.add_patch(Wedge((0,0),r,angle-53,angle+53,width=.0003,fc='none',ec=grid,lw=.48,ls=(0,(1,4))))
                    if step%2==0 or step==ticks or k==2:
                        text(ax,r,angle+51,f'{maximum*step/ticks:g}'+('%' if k==2 else ''),tilt(angle+51),
                             size=7.9,col=muted,bbox=dict(fc='white',ec='none',pad=.2))
                for i,r in enumerate(part):
                    a=angle+32*(i-1)
                    v=r['value']
                    assert 0<v<maximum
                    radius=hub+.604*v/maximum
                    rgb=np.array(to_rgb(scenes[i]))
                    # Monotone opacity gradient; the true outer edge encodes the value.
                    for b in range(45):
                        rr=hub+(radius-hub)*(b+1)/45
                        col=1-(1-rgb)*(.29+.71*(b+1)/45)
                        ax.add_patch(Wedge((0,0),rr,a-13.1,a+13.1,width=(radius-hub)/45+.00025,fc=col,ec=col,lw=.26))
                    text(ax,.281,a,str(i+1),tilt(a),size=11.5,col=scenes[i],bold=True)
                    value=(f'{v:.3f}%' if k==2 else f'{v:.2f}')
                    text(ax,radius+(.147 if k==2 else .113),a,value,tilt(a),size=11.2,bold=(r['rank']==1))
                text(ax,.188,angle,m,tilt(angle-90),size=8.6,bold=True)
                ax.plot([0,xy(hub,angle-60)[0]],[0,xy(hub,angle-60)[1]],color=muted,lw=.7)
            ring(ax,hub,edge=muted,lw=1)
            ax.add_patch(Circle((0,0),.111,fc='#e8edf2',ec=muted,lw=.7,zorder=5))
            text(ax,0,0,park,size=20,bold=True)
            ax.text(0,-1.32,'('+('ab'[j])+') Industrial Park '+park,ha='center',fontsize=15,fontweight='bold')
        fig.text(.5,.025,f'{label}   /   Exploratory post-processing   /   Each sector uses its own scale   /   Bold values mark the lowest error',ha='center',size=10.5,color=muted)
        out(fig,D,'Figure14_'+label)
    if group == "12":
        draw12(path.parent, "C3", rows)
    elif group == "14":
        draw14(path.parent, "C3", rows)
    else:
        raise ValueError(f"Unsupported C3 figure: {group}")


if __name__ == '__main__':
    main()
