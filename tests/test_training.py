import pandas as pd
import torch
import pytest
from pathlib import Path
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
from esci.common import write_json
from esci import common
from esci.model import Ranker, load_tokenizer
from esci.train import run, predict

@pytest.fixture
def tiny_run(tmp_path):
    # Fully synthetic fixture. Never used as real teacher labels or reported quality.
    initial = tmp_path / 'initial'; initial.mkdir()
    (initial / 'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nphone\ncase\nwrong\n', encoding='utf-8')
    tok = BertTokenizerFast(vocab_file=str(initial / 'vocab.txt'))
    tok.save_pretrained(initial)
    cfg = BertConfig(vocab_size=8, hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32, num_labels=1)
    BertForSequenceClassification(cfg).save_pretrained(initial)
    data = tmp_path / 'data'; data.mkdir()
    rows = []
    for q in range(4):
        for i, gain in enumerate([1.,0.]):
            rows.append({'example_id':f'{q}-{i}', 'query_id':str(q), 'query':'phone case',
                         'product_id':str(i), 'product_text':'phone case' if i==0 else 'wrong',
                         'gain':gain, 'fold':q%2, 'slices':''})
    pd.DataFrame(rows[:6]).to_parquet(data/'train.parquet',index=False)
    valid = pd.DataFrame(rows[6:]); valid.to_parquet(data/'valid.parquet',index=False)
    ann = tmp_path/'annotations.json'
    write_json(ann,[{'example_id':r['example_id'],'labels':[int(r['gain']==0),-100,-100,-100],
                    'evidence':[{'query_evidence':'case','product_evidence':r['product_text']},{},{},{}]} for r in rows[:6]])
    output = tmp_path/'run'
    config = dict(model=str(initial), data_dir=str(data), output_dir=str(output), seed=42,
                  device='cpu', precision='fp32', pair_batch_size=2, eval_batch_size=2,
                  gradient_accumulation_steps=2, learning_rate=.001, epochs=1,
                  pairs_per_query=2, max_steps=1, max_length=32, attribute_weight=.2,
                  annotations=str(ann), eval_steps=1)
    return config, output, valid


def test_project_run_keeps_metrics_and_logs_in_separate_directories(tmp_path, monkeypatch, tiny_run):
    config, _, _ = tiny_run
    monkeypatch.setattr(common, 'ROOT', tmp_path)
    legacy = common.path('runs/check')
    assert common.log_directory(legacy) == legacy == tmp_path/'runs/check'
    (tmp_path/'results').mkdir()
    output = run(config, 'runs/check')
    assert output == tmp_path/'results/runs/check'
    assert (output/'best_metrics.json').is_file()
    assert not (output/'train_log.jsonl').exists()
    assert (tmp_path/'logs/runs/check/train_log.jsonl').is_file()

def test_tiny_training_with_auxiliary_loss_and_checkpoint_reload(tiny_run):
    config, output, valid = tiny_run
    run(config)
    assert (output/'completion.json').exists()
    reloaded = Ranker(output/'best')
    results = predict(reloaded, load_tokenizer(output/'best'), valid, 2,32,torch.device('cpu'))
    saved = pd.read_parquet(output/'valid_predictions.parquet')
    assert torch.allclose(torch.tensor(results.score),torch.tensor(saved.score), atol=1e-6)

def test_resume_recovers_optimizer_and_pair_order(tiny_run, tmp_path, monkeypatch):
    config, output, _ = tiny_run
    config.update(checkpoint_steps=1, epochs=2, max_steps=4)
    run(config)
    resumed = tmp_path/'interrupted'
    config['output_dir'] = str(resumed)
    replace = Path.replace

    def interrupt_after_save(source, dest):
        result = replace(source, dest)
        if dest == resumed/'resume.pt':
            raise InterruptedError('simulated stop after checkpoint')
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'replace', interrupt_after_save)
        with pytest.raises(InterruptedError):
            run(config)
    run(config)
    full, recovered = [torch.load(d/'resume.pt', weights_only=True) for d in (output,resumed)]
    assert full['step'] == recovered['step'] == 4
    assert all(torch.equal(value, recovered['model'][key]) for key, value in full['model'].items())
