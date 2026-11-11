"""Compare saved notebook code to a newly pinned reference, not historical provenance."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '9e8a306f78aaea3dfa867f9d7466f231f3a9c62f'


def main():
    reference = ROOT/'ml/provenance/pytorch-tutorials/cifar10_tutorial.py'
    notebook = ROOT/'artifacts/b_step1_public_baseline/notebooks/B_step1_cnn.ipynb'
    upstream = ast.parse(reference.read_text(encoding='utf-8'))
    # Compare executable top-level statements; exclude document-only strings.
    def statements(tree):
        return [ast.dump(node, include_attributes=False) for node in tree.body
                if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value,str))]
    upstream_statements = statements(upstream)
    cells = []
    for index, cell in enumerate(json.loads(notebook.read_text(encoding='utf-8'))['cells']):
        if cell['cell_type'] != 'code' or not ''.join(cell['source']).strip():
            continue
        source = ''.join(cell['source'])
        try:
            nodes = statements(ast.parse(source))
            matched = sum(node in upstream_statements for node in nodes)
            cells.append({'cell_index_zero_based':index,'statements':len(nodes),'matched_statements':matched,
                          'status':'all_statements_found' if matched==len(nodes) else 'different_or_added_statements'})
        except SyntaxError:
            cells.append({'cell_index_zero_based':index,'status':'not_plain_python'})
    result = {'reference_commit':COMMIT,'selected_on':'2026-11-11',
              'reference_url':f'https://github.com/pytorch/tutorials/blob/{COMMIT}/beginner_source/blitz/cifar10_tutorial.py',
              'historical_source_commit':None,'historical_source_verified':False,
              'comparison_scope':'AST statement presence only; ignores comments/order and does not prove ancestry or behavioral equivalence',
              'reference_sha256':hashlib.sha256(reference.read_bytes()).hexdigest(),
              'notebook_sha256':hashlib.sha256(notebook.read_bytes()).hexdigest(),'cells':cells}
    output=ROOT/'reports/cnn_reference_comparison.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Pinned CNN reference compared; historical commit remains unknown.')


if __name__ == '__main__':
    main()
