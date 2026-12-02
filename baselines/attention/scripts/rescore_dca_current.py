"""Metadata-only DCA migration of the FHI-B / AttnReal full runs to the current 989-target registry.

Follows evaluation_records/dca_current_20261109/recompute.py: every archive part and the whole
archive are hash-verified, only scoring evidence is extracted to a temporary directory, the
historical 1,321-target score is reproduced exactly from the archived report, and every current
score is checked by an independent integer closure count. Frozen answers, reports, probabilities
and archives are not modified. No inference is run.

Run from the repository root: python3 baselines/attention/scripts/rescore_dca_current.py
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from egoproof.benchmark import registered_dca as dca

QA = ROOT / 'artifacts/egoproof/bank_20261101/Questions/Questions/paired_conditions/qa.jsonl'
REG = ROOT / 'metadata/primary_classification/dca_registry.json'
OLD_REG = ROOT / 'evaluation_records/paper_main_table/dca_registry.json'
MODEL = 'qwen3-vl-32b-thinking'
OLD_QA_MEMBER = 'shared/Scoring_Package/Questions/paired_conditions/qa.jsonl'
METHODS = {
    'fhi_b': {'label': 'FHI-B', 'run': 'full-fhi-b'},
    'attnreal': {'label': 'AttnReal', 'run': 'full-attnreal-a0.7-T10'},
}
CONTROL = 'full-none'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract(base, archive, dest, wanted):
    """Verify every part and the whole archive; extract only the wanted members."""
    data = bytearray()
    for part in archive['parts']:
        chunk = (base / part['path']).read_bytes()
        assert len(chunk) == part['bytes'] and digest(chunk) == part['sha256'], part['path']
        data.extend(chunk)
    assert len(data) == archive['bytes'] and digest(data) == archive['sha256'], archive['name']
    found = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
        for member in tar:
            if not member.isfile() or member.name not in wanted:
                continue
            assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
            payload = tar.extractfile(member).read()
            target = dest / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            found[member.name] = {'path': member.name, 'sha256': digest(payload), 'bytes': len(payload)}
    return found


def report_member(run, name):
    return f'runs/{run}/report/{MODEL}/{name}'


def rescore_run(registry, original, old_qa, scratch, run):
    items_path = scratch / report_member(run, 'release_item_results.jsonl')
    archived_old = json.loads((scratch / report_member(run, 'registered_dca.json')).read_text())
    assert archived_old['targets'] == 1321 and archived_old['population_sha256'] == original['population_sha256']
    reproduced_old = dca.score(original, dca.load_items(original, items_path))
    items = dca.rebind_items(registry, QA, original, old_qa, items_path)
    result = dca.score(registry, items)
    assert result['complete'], run
    raw = {(r['question_id'], r['condition']): r for r in dca.rows(items_path) if r.get('experiment') == 'main'}
    checks, rows = {}, []
    for condition in dca.CONDITIONS:
        old = archived_old['conditions'][condition]['DCA']
        assert abs(old - reproduced_old['conditions'][condition]['DCA']) < 1e-12, (run, condition)
        count = sum(all(raw[(q, condition)]['correct'] and not raw[(q, condition)]['missing'] for q in closure)
                    for closure in registry['targets'].values())
        independent = count / len(registry['targets'])
        assert abs(independent - result['conditions'][condition]['DCA']) < 1e-12, (run, condition)
        target_correct = sum(raw[(q, condition)]['correct'] and not raw[(q, condition)]['missing']
                             for q in registry['targets'])
        old_uniform = sum(all(raw[(q, condition)]['correct'] for q in closure)
                          for closure in original['targets'].values()) / len(original['targets'])
        checks[condition] = {'successful_closures': count, 'denominator': 989, 'DCA': independent,
                             'correct_targets': target_correct}
        rows.append(dict(run=run, condition=condition, old_1321_layer_balanced_pct=100 * old,
                         old_1321_uniform_pct=100 * old_uniform, new_989_uniform_pct=100 * independent,
                         change_pp=100 * (independent - old), successful_closures=count,
                         target_only_acc_pct=100 * target_correct / 989, correct_targets=target_correct,
                         targets=989, required_questions=1838))
    return result, checks, rows


def main():
    registry = dca.load_registry(REG)
    original = dca.load_registry(OLD_REG)
    dca.validate_registry(registry)
    dca.verify_qa(registry, QA)
    assert registry['target_count'] == 989 and registry['required_question_count'] == 1838
    control_hashes = {}
    for method, spec in METHODS.items():
        method_dir = ROOT / 'methods' / method
        archive_dir = method_dir / 'archive'
        out = method_dir / 'dca_current_989'
        out.mkdir(exist_ok=True)
        manifest_path = archive_dir / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        runs = (spec['run'], CONTROL)
        wanted = {OLD_QA_MEMBER} | {report_member(r, n) for r in runs
                                    for n in ('release_item_results.jsonl', 'registered_dca.json')}
        with tempfile.TemporaryDirectory(prefix='dca-attn-migration-') as scratch:
            scratch = Path(scratch)
            found, archive_checks = {}, []
            for archive in manifest['archives']:
                got = extract(archive_dir, archive, scratch, wanted)
                found.update(got)
                archive_checks.append({'archive': archive['name'], 'sha256': archive['sha256'],
                                       'selected': sorted(got.values(), key=lambda x: x['path'])})
            assert set(found) == wanted, sorted(wanted - set(found))
            old_qa = scratch / OLD_QA_MEMBER
            control_hashes[method] = found[report_member(CONTROL, 'release_item_results.jsonl')]['sha256']
            comparison, receipts, scores = [], [], {}
            for run in runs:
                result, checks, rows = rescore_run(registry, original, old_qa, scratch, run)
                result.update(model=MODEL, run=run, method=spec['label'] if run != CONTROL else 'none',
                              source_manifest=str(manifest_path.relative_to(ROOT)),
                              source_items_member=report_member(run, 'release_item_results.jsonl'),
                              source_qa=str(QA.relative_to(ROOT)), registry=str(REG.relative_to(ROOT)),
                              metadata_only_migration={'model_inputs_and_gold_unchanged': True,
                                                       'original_answers_and_reports_modified': False,
                                                       'original_registry': str(OLD_REG.relative_to(ROOT))},
                              independent_integer_count_check=checks)
                (out / f'{run}.json').write_text(json.dumps(result, indent=2) + '\n')
                comparison += rows
                scores[run] = {r['condition']: r for r in rows}
                receipts.append({'run': run, 'source_items_sha256': found[report_member(run, 'release_item_results.jsonl')]['sha256'],
                                 'archived_registered_dca_sha256': found[report_member(run, 'registered_dca.json')]['sha256'],
                                 'complete': True, 'historical_baseline_reproduced': True,
                                 'independent_integer_counts_match': True})
                print(json.dumps({'method': method, 'run': run,
                                  'clean': checks['clean'], 'misleading': checks['misleading']}), flush=True)
        with (out / 'comparison_all_conditions.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(comparison[0]))
            writer.writeheader()
            writer.writerows(comparison)
        (out / 'verification.json').write_text(json.dumps({
            'method': spec['label'], 'model': MODEL, 'runs': list(runs), 'conditions': list(dca.CONDITIONS),
            'targets': 989, 'required_questions': 1838, 'manifest': str(manifest_path.relative_to(ROOT)),
            'manifest_sha256': digest(manifest_path.read_bytes()), 'archive_checks': archive_checks,
            'original_qa_sha256': found[OLD_QA_MEMBER]['sha256'], 'current_qa_sha256': digest(QA.read_bytes()),
            'registry_sha256': digest(REG.read_bytes()), 'population_sha256': registry['population_sha256'],
            'original_registry_sha256': digest(OLD_REG.read_bytes()), 'receipts': receipts,
            'all_complete': True}, indent=2) + '\n')
        m, n = scores[spec['run']], scores[CONTROL]
        lab = spec['label']
        # Produced separately by scripts/registered_dca_paired_bootstrap.py (see README).
        boot_path = out / f'paired_bootstrap_{spec["run"]}_minus_{CONTROL}.json'
        boot = json.loads(boot_path.read_text()) if boot_path.exists() else None
        if boot:
            assert boot['items_sha256'] == {'left': receipts[0]['source_items_sha256'],
                                            'right': receipts[1]['source_items_sha256']}
            for c in dca.CONDITIONS:
                assert abs(100 * boot['statistics'][c]['difference']
                           - (m[c]['new_989_uniform_pct'] - n[c]['new_989_uniform_pct'])) < 1e-9

        def ci(c):
            if not boot:
                return 'NA'
            s = boot['statistics'][c]
            return f"[{100 * s['ci_low']:+.2f}, {100 * s['ci_high']:+.2f}]"
        lines = [f'# {lab} 当前 DCA 重算（989 targets）', '',
                 f'Qwen3-VL-32B-Thinking 全量 {lab}（`{spec["run"]}`）与同一 HF 执行器的 none（`{CONTROL}`），'
                 '用当前 989-target 注册表（`uniform_target_closures_v1`，每个 target 权重 1/989）重算。'
                 '这是仅针对 DCA 的元数据迁移，不是新的全量评测：没有新推理，原始答案、概率、标准报告和归档都未改动。'
                 '四个条件的闭包覆盖均完整。', '',
                 f'| 条件 | none 旧 1321 (%) | {lab} 旧 1321 (%) | none 当前 989 (%) | {lab} 当前 989 (%) | Δ 当前 (pp) | 95% 配对 CI (pp) |',
                 '|---|---:|---:|---:|---:|---:|---|']
        for c in dca.CONDITIONS:
            lines.append(f"| {c} | {n[c]['old_1321_layer_balanced_pct']:.2f} | {m[c]['old_1321_layer_balanced_pct']:.2f} | "
                         f"{n[c]['new_989_uniform_pct']:.2f} | {m[c]['new_989_uniform_pct']:.2f} | "
                         f"{m[c]['new_989_uniform_pct'] - n[c]['new_989_uniform_pct']:+.2f} | {ci(c)} |")
        lines += ['', f'同一 989 个 target 的 target-only ACC（只看 target 本身，不要求前置题正确）：', '',
                  f'| 条件 | none (%) | {lab} (%) | Δ (pp) |', '|---|---:|---:|---:|']
        for c in dca.CONDITIONS:
            lines.append(f"| {c} | {n[c]['target_only_acc_pct']:.2f} | {m[c]['target_only_acc_pct']:.2f} | "
                         f"{m[c]['target_only_acc_pct'] - n[c]['target_only_acc_pct']:+.2f} |")
        lines += ['', '旧 1321 为层均衡加权，当前 989 为 target 均匀加权；新旧数字的总体和权重都不同，差异不是方法效果。'
                  '配对区间来自 `scripts/registered_dca_paired_bootstrap.py`：数据集内按物理录像有放回重采样，2,000 次，seed 20261021，'
                  '两个运行共用同一组抽样，有效重复比例 100%。四个条件的区间都包含零。target-only ACC 没有区间。截断仍按原协议计错。', '',
                  '校验：归档每个分卷和整体 SHA-256 均已核对；归档中的历史 1321 分数被逐条件精确复现；'
                  '`rebind_items` 核对了原 QA、当前 QA、推理输入字段、条件文本、gold 与评分身份；'
                  '独立整数闭包计数与每个当前分数一致。来源与哈希见 `verification.json`，四个条件的完整数据见 '
                  '`comparison_all_conditions.csv`。', '',
                  '范围：只迁移 DCA。R 措辞修复不在 DCA 节点内；普通准确率、时段定位、概率结果和标准报告不变，'
                  '截断与概率向量缺口仍然保留，严格完成状态仍为未完成。依赖必要性认证没有扩展。', '',
                  '复现：先运行 `python3 baselines/attention/scripts/rescore_dca_current.py`（需要脚本中的当前 QA 路径）；'
                  '再用归档中解出的逐题结果和旧 QA 运行 `scripts/registered_dca_paired_bootstrap.py`（`--original-registry` / `--original-qa` 做同样的元数据迁移），'
                  '最后重新运行第一个脚本，把区间写进本 README。']
        (out / 'README.md').write_text('\n'.join(lines) + '\n')
    assert len(set(control_hashes.values())) == 1, control_hashes


if __name__ == '__main__':
    main()
