"""Render saved train/validation comparison results; no model/data loading."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path


def aggregate_fields(analysis, group, key='model_mae'):
    rows=[field[group] for field in analysis['field_diagnostics'].values()]
    total=sum(row['count'] for row in rows if row[key] is not None)
    return None if not total else sum(row['count']*row[key] for row in rows if row[key] is not None)/total


def numbers(analysis):
    metrics=analysis['metrics'];fields=analysis['field_diagnostics']
    prior=metrics['prior_one_step_observation_prediction']
    post=metrics.get('posterior_observation_reconstruction_diagnostic',{})
    quad=prior['values']['quadrant']
    known_sens=prior['known_mask'].get('sensitivity_excluding_never_present_host_slots',{})
    row={'observation_mae':prior['values']['overall_mae_on_known_values'],
         'observed_value_count':prior['values'].get('observed_value_count'),
         'known_brier':prior['known_mask']['brier'],
         'known_count':prior['known_mask'].get('count'),
         'known_present_slots_brier_sensitivity':known_sens.get('brier'),
         'known_present_slots_count':known_sens.get('count'),
         'posterior_matched_observation_mae':(
             post.get('values',{}).get('overall_mae_on_known_values')
             if post.get('matched_to_prior_rows') else None),
         'quadrant_raw_mae':quad.get('raw_mae'),
         'quadrant_rounded_mae':quad.get('rounded_mae',quad.get('mae')),
         'quadrant_categorical_accuracy':quad.get('categorical_accuracy',quad.get('rounded_accuracy')),
         'reward_mae':metrics['prior_one_step_reward_prediction']['mae_native_reward'],
         'unchanged_mae':aggregate_fields(analysis,'unchanged'),
         'changed_mae':aggregate_fields(analysis,'changed'),
         'new_type_count':fields['type']['newly_known']['count'],
         'new_type_accuracy':fields['type']['newly_known']['model_accuracy']}
    for name in ('scanned','discovered'):
        change=fields[name]['changed'];all_values=fields[name]['all_known']
        row[name+'_changed_count']=change['count']
        row[name+'_changes_correct']=None if change['model_accuracy'] is None else round(change['count']*change['model_accuracy'])
        row[name+'_positive_count']=all_values.get('positive_count',0)
        row[name+'_true_positive']=all_values.get('true_positive',0)
        row[name+'_false_positive']=all_values.get('false_positive',0)
    return row


def comparison_tables(report):
    if report['status']!='COMPLETED':raise ValueError('cannot present incomplete experiment as success')
    tables={}
    for split in ('train','validation'):
        rows={'original_checkpoint':numbers(report['reference'][split])}
        for arm in ('baseline','prior_loss'):
            for kind in ('selected','final'):
                rows[arm+'_'+kind]=numbers(report['arms'][arm][kind][split])
        reference=report['reference'][split]
        metrics=reference['metrics'];fields=reference['field_diagnostics']
        pers=metrics['persistence_observation_baseline']
        pers_quad=pers['values']['quadrant']
        pers_sens=pers['known_mask'].get('sensitivity_excluding_never_present_host_slots',{})
        rows['persistence']={'observation_mae':pers['values']['overall_mae_on_known_values'],
            'observed_value_count':pers['values'].get('observed_value_count'),
            'known_brier':pers['known_mask']['brier'],
            'known_count':pers['known_mask'].get('count'),
            'known_present_slots_brier_sensitivity':pers_sens.get('brier'),
            'known_present_slots_count':pers_sens.get('count'),
            'quadrant_raw_mae':pers_quad.get('raw_mae'),
            'quadrant_rounded_mae':pers_quad.get('rounded_mae',pers_quad.get('mae')),
            'quadrant_categorical_accuracy':pers_quad.get('categorical_accuracy',pers_quad.get('rounded_accuracy')),
            'unchanged_mae':aggregate_fields(reference,'unchanged','persistence_mae'),
            'changed_mae':aggregate_fields(reference,'changed','persistence_mae'),
            'new_type_count':fields['type']['newly_known']['count'],
            'new_type_accuracy':fields['type']['newly_known']['persistence_accuracy']}
        rows['zero_reward']={'reward_mae':metrics['prior_one_step_reward_prediction']['zero_prediction_baseline_mae']}
        tables[split]=rows
    return tables


def assess(tables):
    rows=tables['validation'];e=rows['prior_loss_selected'];b=rows['baseline_selected'];p=rows['persistence']
    def change_gain(name):
        first,second=e[name+'_changes_correct'],b[name+'_changes_correct']
        return None if first is None or second is None else first-second
    return {'observation_better_than_control':e['observation_mae']<b['observation_mae'],
            'knownness_better_than_control':e['known_brier']<b['known_brier'],
            'reward_not_worse_than_control':e['reward_mae']<=b['reward_mae'],
            'observation_beats_persistence':e['observation_mae']<p['observation_mae'],
            'knownness_beats_persistence':e['known_brier']<p['known_brier'],
            'scanned_change_gain_vs_control':change_gain('scanned'),
            'discovered_change_gain_vs_control':change_gain('discovered'),
            'scope':'one-seed development comparison, not policy/fidelity/generalization validation'}


def plot_curves(report,path):
    os.environ.setdefault('MPLCONFIGDIR', str(path.resolve()/'matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(16,12),constrained_layout=True)
    settings=[('observation_mae','Known-value observation MAE'),('known_brier','Known-mask Brier'),
              ('reward_mae','Native reward MAE'),('selection','Common forecast selection loss'),
              ('scanned_changes_correct','Correct scanned changes'),
              ('discovered_changes_correct','Correct discovered changes'),
              ('unchanged_mae','Unchanged-field MAE'),('changed_mae','Changed-field MAE'),
              ('base_loss','Common base training loss (not forecast quality)')]
    styles={'baseline':('#2463a6','o'),'prior_loss':('#d56a14','s')}
    reference=report['reference']['validation'];m=reference['metrics']
    baselines={'observation_mae':m['persistence_observation_baseline']['values']['overall_mae_on_known_values'],
               'known_brier':m['persistence_observation_baseline']['known_mask']['brier'],
               'reward_mae':m['prior_one_step_reward_prediction']['zero_prediction_baseline_mae'],
               'unchanged_mae':aggregate_fields(reference,'unchanged','persistence_mae'),
               'changed_mae':aggregate_fields(reference,'changed','persistence_mae')}
    for ax,(key,title) in zip(axes.flat,settings):
        for arm in ('baseline','prior_loss'):
            color,marker=styles[arm];data=report['arms'][arm]
            if key=='base_loss':
                x=[r['update'] for r in data['history']]
                y=[r.get('base_loss',r['loss']) for r in data['history']]
            else:
                x=[r['update'] for r in data['validations']]
                y=[r['selection']['prior_forecast_loss'] if key=='selection' else numbers(r['analysis'])[key]
                   for r in data['validations']]
            ax.plot(x,y,color=color,marker=None if key=='base_loss' else marker,markersize=3,label=arm)
            if key!='base_loss':ax.axvline(data['selected_update'],color=color,alpha=.25,linestyle=':')
        if key in baselines:ax.axhline(baselines[key],color='black',linestyle='--',linewidth=1,label='zero reward' if key=='reward_mae' else 'persistence')
        ax.set_title(title,fontsize=10);ax.set_xlabel('Additional WM updates after source update 200')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
        if key.endswith('changes_correct'):ax.set_ylabel('Count (validation transitions)')
    fig.suptitle('15-host Red World Model: matched continuation, validation only',fontsize=14)
    for suffix in ('png','svg','pdf'):fig.savefig(path/('learning_curves.'+suffix),dpi=170)
    plt.close(fig)


def render(run,make_plots=True):
    run=Path(run);report=json.loads((run/'report.json').read_text())
    tables=comparison_tables(report);assessment=assess(tables)
    with (run/'comparison_metrics.json').open('x') as file:json.dump({'tables':tables,'assessment':assessment},file,indent=2)
    for split,rows in tables.items():
        keys=sorted(set(k for row in rows.values() for k in row))
        with (run/(split+'_comparison.csv')).open('x',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=['model']+keys);writer.writeheader()
            for name,row in rows.items():writer.writerow({'model':name,**row})
    if make_plots:plot_curves(report,run)
    print(json.dumps({'tables':tables,'assessment':assessment},indent=2))
    return tables,assessment


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();render(args.run)


if __name__=='__main__':main()
