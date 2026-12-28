"""Export the completed RQ1 validation to an Excel workbook using stdlib OOXML."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

ARMS = ('world_model', 'gnn_ppo', 'ppo')
LABELS = {'world_model': 'World Model paper', 'gnn_ppo': 'GNN-PPO', 'ppo': 'PPO'}
PERCENT = 2


def column(index: int) -> str:
    result = ''
    while index:
        index, digit = divmod(index - 1, 26)
        result = chr(65 + digit) + result
    return result


def cell_xml(reference: str, value: object, *, style: int = 0) -> str:
    if value is None or value == '':
        return ''
    attr = f' s="{style}"' if style else ''
    if isinstance(value, bool):
        return f'<c r="{reference}" t="b"{attr}><v>{int(value)}</v></c>'
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f'nonfinite spreadsheet value at {reference}')
        return f'<c r="{reference}"{attr}><v>{value:.15g}</v></c>'
    return (f'<c r="{reference}" t="inlineStr"{attr}><is><t xml:space="preserve">'
            f'{escape(str(value))}</t></is></c>')


def write_sheet(book: ZipFile, number: int, headers: list[str], rows,
                *, percent_columns: set[int] = frozenset(),
                widths: dict[int, int] | None = None) -> int:
    path = f'xl/worksheets/sheet{number}.xml'
    count = 0
    with book.open(path, 'w') as stream:
        def emit(value: str) -> None:
            stream.write(value.encode('utf-8'))

        emit('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>')
        emit('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">')
        emit('<sheetViews><sheetView workbookViewId="0" rightToLeft="1">'
             '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
             '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/>'
             '</sheetView></sheetViews>')
        emit('<sheetFormatPr defaultRowHeight="16"/>')
        emit('<cols>')
        for index in range(1, len(headers) + 1):
            width = (widths or {}).get(index, 18)
            emit(f'<col min="{index}" max="{index}" width="{width}" customWidth="1"/>')
        emit('</cols><sheetData>')
        emit('<row r="1" ht="29" customHeight="1">')
        for index, header in enumerate(headers, 1):
            emit(cell_xml(f'{column(index)}1', header, style=1))
        emit('</row>')
        for row_number, row in enumerate(rows, 2):
            if len(row) != len(headers):
                raise ValueError(f'sheet {number} row {row_number} has incorrect width')
            emit(f'<row r="{row_number}">')
            for index, value in enumerate(row, 1):
                emit(cell_xml(f'{column(index)}{row_number}', value,
                              style=PERCENT if index in percent_columns else 0))
            emit('</row>')
            count += 1
        emit('</sheetData>')
        emit(f'<autoFilter ref="A1:{column(len(headers))}{count + 1}"/>')
        emit('</worksheet>')
    return count


def write_container(book: ZipFile, names: list[str]) -> None:
    types = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
             '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
             '<Default Extension="xml" ContentType="application/xml"/>',
             '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
             '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>']
    types.extend(f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
                 'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                 for i in range(1, len(names) + 1))
    types.append('</Types>')
    book.writestr('[Content_Types].xml', ''.join(types))
    book.writestr('_rels/.rels',
                 '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 '<Relationship Id="rId1" '
                 'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                 'Target="xl/workbook.xml"/></Relationships>')
    sheets = ''.join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
                     for i, name in enumerate(names, 1))
    book.writestr('xl/workbook.xml',
                 '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                 f'<sheets>{sheets}</sheets><calcPr calcId="191029"/></workbook>')
    relationships = ''.join(
        f'<Relationship Id="rId{i}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(names) + 1))
    relationships += (
        f'<Relationship Id="rId{len(names) + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>')
    book.writestr('xl/_rels/workbook.xml.rels',
                 '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 f'{relationships}</Relationships>')
    book.writestr('xl/styles.xml',
                 '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                 '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                 '<numFmts count="1"><numFmt numFmtId="164" formatCode="0.0%"/></numFmts>'
                 '<fonts count="2">'
                 '<font><sz val="11"/><name val="Aptos"/></font>'
                 '<font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Aptos"/></font>'
                 '</fonts><fills count="2">'
                 '<fill><patternFill patternType="none"/></fill>'
                 '<fill><patternFill patternType="solid"><fgColor rgb="FF163B65"/>'
                 '<bgColor indexed="64"/></patternFill></fill>'
                 '</fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/>'
                 '</border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" '
                 'fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="3">'
                 '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
                 '<xf numFmtId="0" fontId="1" fillId="1" borderId="0" xfId="0" '
                 'applyFont="1" applyFill="1"><alignment wrapText="1"/></xf>'
                 '<xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" '
                 'applyNumberFormat="1"/>'
                 '</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" '
                 'builtinId="0"/></cellStyles></styleSheet>')


def export(report_path: Path, analysis_path: Path, prior_path: Path,
           compact_path: Path, output: Path) -> dict:
    report = json.loads(report_path.read_text())
    analysis = json.loads(analysis_path.read_text())
    prior = json.loads(prior_path.read_text())
    compact = json.loads(compact_path.read_text())
    seeds, budgets = report['training_seeds'], report['budgets']
    if (len(seeds) != 8 or budgets != [3000, 4000, 5000]
            or len(report['runs']) != len(seeds)
            or analysis['training_seeds'] != seeds):
        raise ValueError('expected completed fixed eight-seed, three-budget panel')
    for run in report['runs']:
        if any(len(run[arm]) != len(budgets) for arm in ARMS):
            raise ValueError('incomplete run panel')
    names = ['Summary', 'PerSeed', 'Runs', 'Threshold', 'BlueAudit',
             'EndpointAudit', 'Episodes', 'PriorRuns', 'Protocol']

    def summary_rows():
        for budget in budgets:
            key = str(budget)
            wm = analysis['arms']['world_model']['success_rates_by_budget'][key]['mean']
            gnn = analysis['arms']['gnn_ppo']['success_rates_by_budget'][key]['mean']
            ppo = analysis['arms']['ppo']['success_rates_by_budget'][key]['mean']
            dp = analysis['paired_differences']['world_model_minus_ppo'][key]
            dg = analysis['paired_differences']['world_model_minus_gnn_ppo'][key]
            yield [budget, wm, gnn, ppo, dp['mean'], *dp['bootstrap_95_interval'],
                   dg['mean'], *dg['bootstrap_95_interval']]

    def per_seed_rows():
        for run in report['runs']:
            seed = run['training_seed']
            for index, budget in enumerate(budgets):
                rows = {arm: run[arm][index] for arm in ARMS}
                rates = {arm: rows[arm]['escalation_rate'] for arm in ARMS}
                yield [seed, budget, rates['world_model'], rates['gnn_ppo'],
                       rates['ppo'], rates['world_model'] - rates['ppo'],
                       rates['world_model'] - rates['gnn_ppo'],
                       *[rows[arm]['evaluation_escalations'] for arm in ARMS]]

    def run_rows():
        for run in report['runs']:
            for index, budget in enumerate(budgets):
                for arm in ARMS:
                    row = run[arm][index]
                    yield [LABELS[arm], run['training_seed'], budget,
                           row['evaluation_episodes'], row['evaluation_escalations'],
                           row['escalation_rate'], row['training_escalations'],
                           row['blue_deploy_selected'], row['blue_deploy_succeeded'],
                           row['checkpoint']]

    def threshold_rows():
        for run in report['runs']:
            crossing = run['first_sustained_crossing']
            yield [run['training_seed'], *[
                crossing[arm] if crossing[arm] is not None else 'מצונזר עד 5,000'
                for arm in ARMS]]

    def blue_rows():
        for arm in ARMS:
            row = analysis['arms'][arm]['blue_deployments']
            yield [LABELS[arm], row['selected'], row['succeeded'],
                   row['succeeded'] / row['selected'] if row['selected'] else None]

    def endpoint_rows():
        for arm in ARMS:
            for index, budget in enumerate(budgets):
                episodes = [episode for run in report['runs']
                            for episode in run[arm][index]['evaluation']['episodes']]
                any_escalation = sum(bool(e['escalation_observed']) for e in episodes)
                server_escalation = sum(any(host in {f'server{i}' for i in range(5)}
                                            for host in e['escalated_hosts']) for e in episodes)
                task_success = sum(bool(e['task_success']) for e in episodes)
                yield [LABELS[arm], budget, len(episodes), any_escalation,
                       any_escalation / len(episodes), server_escalation,
                       server_escalation / len(episodes), task_success,
                       task_success / len(episodes)]

    def episode_rows():
        for run in report['runs']:
            for index, budget in enumerate(budgets):
                for arm in ARMS:
                    for episode in run[arm][index]['evaluation']['episodes']:
                        yield [LABELS[arm], run['training_seed'], budget,
                               episode['seed'], int(episode['escalation_observed']),
                               episode['first_escalation_step'], episode['return'],
                               episode['steps'], episode['blue_responses'],
                               episode['blue_deploy_successes'],
                               ', '.join(episode['escalated_hosts'])]

    def prior_rows():
        for label, data in [('פיתוח paper 24.12', prior), ('אימות compact 20.12', compact)]:
            for budget in budgets:
                key = str(budget)
                yield [label, budget, *[
                    data['arms'][arm]['success_rates_by_budget'][key]['mean']
                    for arm in ARMS]]

    protocol_rows = [
        ['שאלת המחקר', 'האם World Model מגיע להעלאת הרשאות בפחות אינטראקציות מאשר GNN-PPO ו־PPO?'],
        ['סביבה', 'CyberWheel; רשת של 15 מחשבים; מגן Blue מתוסרט עם הצבת מחשבי דמה'],
        ['סוכנים', 'Red World Model paper (DreamerV3-inspired), Red GNN-PPO, Red PPO'],
        ['מדד הצלחה', 'אירוע escalated שנצפה בסימולטור בתוך אפיזודה של 50 צעדים'],
        ['תקציבי אימון', '3,000; 4,000; 5,000 צעדי סביבה. כל תקציב מאומן מאפס'],
        ['איסוף התחלתי', '10 אפיזודות prefill כלולות בתקציב של כל זרוע'],
        ['זרעי אימון', ', '.join(map(str, seeds))],
        ['זרעי הערכה', f"{report['evaluation_seed']}–{report['evaluation_seed'] + report['evaluation_episodes_per_checkpoint'] - 1}"],
        ['הערכה', '200 אפיזודות לכל checkpoint; 72 checkpoints; 14,400 אפיזודות בסך הכול'],
        ['מגן Blue', 'פעולות הצבת מחשבי דמה נבדקו לפי בחירה והצלחה בפועל'],
        ['מדד יעילות דגימה', '35% הצלחה בשתי נקודות תקציב רצופות; היעדר חצייה מדווח כמצונזר'],
        ['רווחי סמך', 'bootstrap זוגי 95%; דגימה מחדש ברמת זרע אימון, לא ברמת אפיזודת הערכה'],
        ['תחום הטענה', 'שחזור בזרעים חדשים באותה רשת; לא הוכחה להכללה לרשתות אחרות'],
        ['מגבלת מדד ההצלחה', 'המדד הראשי הוא escalated במחשב כלשהו; אינו מחייב העלאת הרשאות בשרת יעד או השלמת task_success. ראו EndpointAudit'],
        ['גודל מודלים', 'מספר פרמטרים ב-checkpoint לדוגמה: World Model 22,031,759; GNN-PPO 60,145; PPO 185,137. אין בידוד של השפעת הארכיטקטורה מגודל המודל'],
        ['שם המימוש', 'World Model בהשראת DreamerV3; paper הוא גודל תצורה מקומי, לא מימוש מלא מאומת'],
        ['מקור תוצאות גולמיות', str(report_path)],
        ['מקור ניתוח', str(analysis_path)],
        ['מניפסט שחזור', str(report_path.parent / 'provenance.json')],
    ]

    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with ZipFile(output, 'w', compression=ZIP_DEFLATED, compresslevel=6) as book:
        write_container(book, names)
        counts['Summary'] = write_sheet(book, 1,
            ['צעדי אימון', 'World Model', 'GNN-PPO', 'PPO', 'WM פחות PPO',
             'גבול תחתון 95%', 'גבול עליון 95%', 'WM פחות GNN',
             'גבול תחתון 95%', 'גבול עליון 95%'], summary_rows(),
            percent_columns=set(range(2, 11)))
        counts['PerSeed'] = write_sheet(book, 2,
            ['זרע אימון', 'צעדי אימון', 'World Model', 'GNN-PPO', 'PPO',
             'WM פחות PPO', 'WM פחות GNN', 'הצלחות WM מתוך 200',
             'הצלחות GNN מתוך 200', 'הצלחות PPO מתוך 200'], per_seed_rows(),
            percent_columns={3, 4, 5, 6, 7})
        counts['Runs'] = write_sheet(book, 3,
            ['סוכן', 'זרע אימון', 'צעדי אימון', 'אפיזודות הערכה', 'הצלחות בהערכה',
             'שיעור הצלחה', 'הצלחות באימון', 'הצבות Blue נבחרו',
             'הצבות Blue הצליחו', 'checkpoint'], run_rows(),
            percent_columns={6}, widths={10: 75})
        counts['Threshold'] = write_sheet(book, 4,
            ['זרע אימון', 'חציית World Model', 'חציית GNN-PPO', 'חציית PPO'],
            threshold_rows(), widths={2: 24, 3: 24, 4: 24})
        counts['BlueAudit'] = write_sheet(book, 5,
            ['סוכן', 'הצבות נבחרו', 'הצבות הצליחו', 'שיעור הצלחה'], blue_rows(),
            percent_columns={4})
        counts['EndpointAudit'] = write_sheet(book, 6,
            ['סוכן', 'צעדי אימון', 'אפיזודות', 'העלאה בכל מחשב', 'שיעור כל מחשב',
             'העלאה בשרת יעד', 'שיעור שרת יעד', 'השלמת יעד התקיפה', 'שיעור השלמה'],
            endpoint_rows(), percent_columns={5, 7, 9})
        counts['Episodes'] = write_sheet(book, 7,
            ['סוכן', 'זרע אימון', 'צעדי אימון', 'זרע הערכה', 'העלאת הרשאות 1/0',
             'צעד העלאה ראשון', 'תגמול', 'צעדים באפיזודה', 'הצבות Blue נבחרו',
             'הצבות Blue הצליחו', 'מחשבים עם העלאת הרשאות'], episode_rows(),
            widths={11: 48})
        counts['PriorRuns'] = write_sheet(book, 8,
            ['הרצה', 'צעדי אימון', 'World Model', 'GNN-PPO', 'PPO'], prior_rows(),
            percent_columns={3, 4, 5}, widths={1: 25})
        counts['Protocol'] = write_sheet(book, 9, ['פריט', 'הגדרה'], protocol_rows,
                                         widths={1: 25, 2: 100})
    if counts != {'Summary': 3, 'PerSeed': 24, 'Runs': 72, 'Threshold': 8,
                  'BlueAudit': 3, 'EndpointAudit': 9, 'Episodes': 14400,
                  'PriorRuns': 6, 'Protocol': 19}:
        raise AssertionError(f'unexpected workbook row counts: {counts}')
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--prior-paper-analysis', type=Path, required=True)
    parser.add_argument('--compact-analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    counts = export(args.report, args.analysis, args.prior_paper_analysis,
                    args.compact_analysis, args.output)
    print(json.dumps({'output': str(args.output), 'rows': counts}, ensure_ascii=False))


if __name__ == '__main__':
    main()
