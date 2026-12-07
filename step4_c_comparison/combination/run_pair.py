"""Run the missing cell of the 2 × 2 learning-rate and step-count comparison."""
import csv
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ft
import run as original
from contracts.step2 import file_sha256
from scripts.reproduce import EXPECTED_PROFILES, implementation_hash, read_json
from scripts.run_step4 import PILOT, evaluate, freeze, gpu_report
from step4_review import select_candidate
from threadpoolctl import threadpool_limits


OUTPUT = HERE / 'results'
PREVIOUS = original.OUT
KEY = 'lr_steps'
RECIPE = {'learning_rate': 0.0002, 'steps': 100}
CELLS = ('default', 'lr', 'steps', KEY)
HISTORIES = ('early', 'late')


def register_recipe():
    ft.check(all(KEY not in registry or registry[KEY] == value for registry, value in (
        (ft.CHANGES, RECIPE), (ft.NAMES, '학습률 + 스텝 수'), (ft.SETTINGS, '학습률 0.0002 · 100스텝'))), 'recipe collision')
    ft.CHANGES[KEY] = RECIPE
    ft.NAMES[KEY] = '학습률 + 스텝 수'
    ft.SETTINGS[KEY] = '학습률 0.0002 · 100스텝'


def event(message):
    line = f'{datetime.now(timezone.utc).isoformat(timespec="seconds")} {message}'
    print(line, file=sys.__stdout__, flush=True)
    with (OUTPUT/'events.log').open('a', encoding='utf8') as stream:
        print(line, file=stream)


def load_index(root, profile):
    return read_json(root/'indexes'/(profile+'.json'))


def training_losses(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return [(int(row['step']), row['batch_set'], float(row['loss'])) for row in csv.DictReader(stream)]


def train_cell(parent, runtime, protocol):
    run = parent.run(OUTPUT/'models', KEY, 'fit', runtime, protocol)
    old_roots = {k: PREVIOUS/'models'/k for k in ('lr', 'steps')}
    old_indexes = {k: load_index(root, parent.profile) for k, root in old_roots.items()}
    ft.check(all(i['research_verified'] and i['status']=='PASS' and i['source']==parent.source
                 for i in old_indexes.values()), 'old single-factor training sources')
    evidence = {}
    for history in HISTORIES:
        current = original.fit_job(run, parent, history)
        reference = original.fit_job(run, parent, history, reference=True)
        evidence[history] = original.check_pair(parent, history, KEY, current, reference)
        for role, folder in (('original', current), ('reference', reference)):
            name = role+'_'+history
            new_trace = read_json(folder/'ft_trace.json')['batches']
            old_steps_trace = original.recorded(old_roots['steps'], old_indexes['steps'], name, 'ft_trace.json')
            old_lr_history = original.recorded(old_roots['lr'], old_indexes['lr'], name, 'training_history.csv')
            old_lr_trace = original.recorded(old_roots['lr'], old_indexes['lr'], name, 'ft_trace.json')
            ft.check(len(new_trace)==100 and new_trace == read_json(old_steps_trace)['batches']
                     and new_trace[:50] == read_json(old_lr_trace)['batches'], 'matched 50 and 100 batches')
            losses = training_losses(folder/'training_history.csv')
            ft.check(len(losses)==100 and losses[:50]==training_losses(old_lr_history), '50-step learning-rate replay')
            method = read_json(folder/'method_config.json')
            earlier = read_json(original.recorded(old_roots['steps'], old_indexes['steps'], name, 'method_config.json'))
            ft.check(method['source_checkpoint_sha256']==earlier['source_checkpoint_sha256'] and
                     method['params']=={**earlier['params'], 'learning_rate':RECIPE['learning_rate']} and
                     method['trainable_parameters']==earlier['trainable_parameters']==1125642,
                     'same parent, optimizer, sampling, steps and training scope')
    run.index.update(status='PASS', research_verified=True, pairing=evidence, same_100_batches=True,
                     high_rate_first_50_losses_identical=True)
    run.save()
    return run


def pilot_receipt(parent, train, runtime, protocol):
    inputs = {}
    for key in CELLS[:-1]:
        root = PREVIOUS/'validation'/key
        idx = load_index(root, PILOT)
        inputs[key] = []
        for h in HISTORIES:
            name = 'evaluate_'+h+('_default' if key=='default' else '')
            original.recorded(root, idx, name, 'metrics/metrics.csv')
            inputs[key].append(original.job_dir(root, idx, name))
    baseline_root = PREVIOUS/'validation/default'
    baseline = load_index(baseline_root, PILOT)
    run = parent.run(OUTPUT/'validation', KEY, 'validation', runtime, protocol)
    inputs[KEY] = []
    cache = {}
    for h in HISTORIES:
        current = original.predict_one(run, parent, h, original.job_checkpoint(train.root, train.index, 'original_'+h),
                                       parent.retain, h, 'M2', cache, val=True)
        previous = original.recorded(baseline_root, baseline, 'predict_'+h+'_before', 'predictions/model_predictions.parquet')
        target = original.recorded(baseline_root, baseline, 'predict_'+h+'_target', 'predictions/model_predictions.parquet')
        inputs[KEY].append(evaluate(run, h, parent.prepared, h, current, target, previous, validation_only=True))
    receipt = OUTPUT/'validation_selection.json'
    review = select_candidate(inputs, receipt, baseline='default', max_accuracy_drop=0,
                              settings={k:{**ft.DEFAULT, **ft.CHANGES.get(k,{})} for k in CELLS})
    run.index.update(status='PASS', research_verified=True)
    run.save()
    event('Four-cell Validation-only comparison locked; validation preference: '+review['validation_preference'])
    return file_sha256(receipt)


def evaluate_cell(parent, train, runtime, protocol, locked):
    run = parent.run(OUTPUT/'formal', KEY, 'formal', runtime, protocol, locked)
    cache = {}
    for h in HISTORIES:
        def prediction(name, role):
            checkpoint = original.job_checkpoint(train.root, train.index, role+'_'+h)
            return original.predict_one(run, parent, name, checkpoint, parent.retain, h, 'M2', cache)
        current = prediction(h, 'original')
        fitted_reference = prediction('r_'+h, 'reference')
        before = original.recorded(original.PARENT, parent.index, 'predict_'+h+'_step200', 'predictions/model_predictions.parquet')
        reference = original.recorded(original.PARENT, parent.index, 'predict_r_'+h+'_step200', 'predictions/model_predictions.parquet')
        for policy, target in (('paired_original',reference), ('paired_finetuned',fitted_reference)):
            folder = evaluate(run, h+'_'+policy, parent.prepared, h, current, target, before, policy=policy)
            result = read_json(folder/'metrics/evaluation_report.json')
            ft.check(result['reference_policy']==policy and result['run_mode']=='research' and not result['holdout_accessed']
                     and result['prediction_rows']==14000 and set(result['eval_sets'])==set(original.EVAL_SETS)
                     and result['context']['step']==300 and result['context']['history']==h, 'formal cohort / checkpoint')
    run.index.update(status='PASS', research_verified=True, training_group=train.index['comparison_group_id'])
    run.save()
    return {'profile':parent.profile, 'candidate':KEY, 'group':run.index['comparison_group_id']}


def main():
    register_recipe()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT/'execution.log').open('a', encoding='utf8', buffering=1) as log, redirect_stdout(log), threadpool_limits(limits=1):
        runtime = gpu_report()
        previous = read_json(PREVIOUS/'protocol.json')
        completion = read_json(PREVIOUS/'completion.json')
        old_selection = read_json(PREVIOUS/'validation_selection.json')
        ft.check(completion['status']=='PASS' and old_selection['validation_preference']=='steps' and
                 file_sha256(PREVIOUS/'protocol.json')==completion['protocol_sha256'] and
                 file_sha256(PREVIOUS/'validation_selection.json')==completion['selection_sha256'] and
                 previous['runtime']==runtime and previous['implementation_sha256']==implementation_hash() and
                 previous['runner_sha256']==file_sha256(Path(original.__file__)) and
                 previous['ft_sha256']==file_sha256(Path(ft.__file__)), 'verified parent comparison and runtime')
        spec = {'design':'exploratory 2x2 follow-up after viewing single-factor results', 'base':'wide_decay',
                'run_mode':'research', 'profiles':EXPECTED_PROFILES, 'histories':HISTORIES, 'runtime':runtime,
                'cells':{k:{**ft.DEFAULT, **ft.CHANGES.get(k,{})} for k in CELLS}, 'new_cell':KEY,
                'baseline':'default', 'existing_single_factor_B3':'steps', 'batch_size':50, 'optimizer':'fresh Adam',
                'reference':['paired_original','paired_finetuned'], 'primary':'paired_original/CNN, equally weighted 16 paired cases',
                'comparisons':['combination minus B2 default','combination minus lr only','combination minus steps only'],
                'pilot':PILOT, 'pilot_review':'existing accuracy floor and mean Validation Gap; exploratory four-cell comparison',
                'prior_protocol_sha256':completion['protocol_sha256'], 'prior_selection_sha256':completion['selection_sha256'],
                'previous_report_sha256':file_sha256(original.ROOT/'report/final/tables.json'),
                'prior_completion_sha256':file_sha256(PREVIOUS/'completion.json'), 'source_sha256':file_sha256(Path(__file__))}
        spec['histories'] = list(HISTORIES)
        freeze(OUTPUT/'protocol.json', spec)
        protocol = file_sha256(OUTPUT/'protocol.json')
        parent = original.Parent(PILOT)
        train = train_cell(parent,runtime,protocol)
        locked = pilot_receipt(parent,train,runtime,protocol)
        cases = []
        for profile in EXPECTED_PROFILES:
            if profile != PILOT:
                parent = original.Parent(profile)
                train = train_cell(parent,runtime,protocol)
            cases.append(evaluate_cell(parent,train,runtime,protocol,locked))
            event(f'Formal PASS {profile}; {len(cases)}/8 profiles')
        freeze(OUTPUT/'completion.json',{'status':'PASS','protocol_sha256':protocol,'selection_sha256':locked,'cases':cases})
        event('Verified 16 Original and 16 matching Reference fits, and both reference policies.')


if __name__ == '__main__':
    main()
