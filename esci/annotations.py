"""Validate independently produced teacher responses; no paid API calls here."""
import argparse
import json
from .common import ASPECTS, STATUS, path, write_json

def validate_response(response, request, *, require_approval=True):
    if str(response['example_id']) != str(request['example_id']):
        raise ValueError('Mismatched example ID')
    if require_approval and response.get('review_status') != 'approved':
        raise ValueError('Record is not approved for training')
    if not response.get('teacher_model') or not response.get('prompt_version'):
        raise ValueError('Missing teacher provenance')
    attributes = response['attributes']
    if set(attributes) != set(ASPECTS):
        raise ValueError('Require exactly the four fixed aspects')
    labels = []
    for aspect in ASPECTS:
        item = attributes[aspect]
        status = item['status']
        if status not in {*STATUS, 'not_applicable'}:
            raise ValueError('Unknown status')
        query_evidence = item.get('query_evidence', '')
        product_evidence = item.get('product_evidence', '')
        if query_evidence and query_evidence not in request['query']:
            raise ValueError('Query evidence is not a verbatim input substring')
        if product_evidence and product_evidence not in request['product_text']:
            raise ValueError('Product evidence is not a verbatim input substring')
        if status in ('match','conflict') and (not query_evidence or not product_evidence):
            raise ValueError('Match/conflict requires evidence on both sides')
        labels.append(-100 if status == 'not_applicable' else STATUS[status])
    return {'example_id': str(response['example_id']), 'labels': labels,
            'evidence': [{k: attributes[a].get(k, '') for k in ['query_evidence','product_evidence']} for a in ASPECTS],
            'teacher_model': response['teacher_model'], 'prompt_version': response['prompt_version']}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--requests', required=True)
    ap.add_argument('--responses', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    requests = [json.loads(line) for line in path(args.requests).read_text(encoding='utf-8').splitlines() if line.strip()]
    lookup = {str(x['example_id']): x for x in requests}
    if len(lookup) != len(requests):
        raise ValueError('Duplicate request IDs')
    accepted, rejected, seen = [], [], set()
    for line in path(args.responses).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        response = json.loads(line)
        eid = str(response.get('example_id'))
        try:
            if eid in seen:
                raise ValueError('Duplicate response ID')
            seen.add(eid)
            if eid not in lookup:
                raise ValueError('Unknown request ID')
            accepted.append(validate_response(response, lookup[eid]))
        except ValueError as error:
            rejected.append({'example_id': eid, 'reason': str(error)})
    if any(x['reason'] == 'Duplicate response ID' for x in rejected):
        raise ValueError('Duplicate responses: resolve explicitly before training')
    write_json(args.output, accepted)
    write_json(path(args.output).with_suffix('.audit.json'), {'accepted': len(accepted), 'rejected': rejected,
               'missing_response_ids': sorted(set(lookup) - seen)})
    print(f'Accepted {len(accepted)}; rejected {len(rejected)}. Evidence checks do not establish semantic correctness.')

if __name__ == '__main__':
    main()
