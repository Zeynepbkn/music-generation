"""Train only the new chroma adapter; own baseline and codec/renderers stay frozen."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.guided_token_dataset import GuidedTokenSequences
from src.data.mel_dataset import load_split, track_weights
from src.experiments import snapshot_code
from src.models.guided_transformer import GuidedMusicTransformer
from src.models.transformer import token_loss

EXP = Path('experiments/chroma_rehber_pilot')


def load_pilot_model(path, device='cuda'):
    adapter = torch.load(path, map_location='cpu', weights_only=False)
    baseline = torch.load(adapter['pilot']['baseline'], map_location='cpu', weights_only=False)
    model = GuidedMusicTransformer(baseline['config']['model'], len(baseline['config']['tag_vocab']),
                                   adapter['pilot']['adapter_width'])
    missing, unexpected = model.load_state_dict(baseline['model'], strict=False)
    if unexpected or not all(k.startswith('guide_adapter.') for k in missing):
        raise ValueError('incompatible baseline')
    model.guide_adapter.load_state_dict(adapter['adapter'])
    return model.to(device).eval(), adapter


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    totals, count = dict(guided=0., baseline=0., shuffled=0.), 0
    for batch in loader:
        seq, tags, seconds, guide, valid = [x.to(device) for x in batch]
        inputs, targets = seq[:, :, :-1], seq[:, :, 1:]
        n = int((targets != model.size).sum())
        for label, g, v in (('guided', guide, valid), ('baseline', None, None),
                            ('shuffled', guide.roll(1, 0), valid.roll(1, 0))):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(inputs, tags, seconds, g, v)
            totals[label] += float(token_loss(logits, targets, model.size)[0])*n
        count += n
    return {**{k: v/count for k, v in totals.items()}, 'tokens': count}


def select_validation(rows, per_style=2):
    rng = random.Random(19)
    return [r for style in sorted({r['style'] for r in rows})
            for r in rng.sample(sorted([r for r in rows if r['style'] == style], key=lambda r:r['track_id']), per_style)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    pilot = yaml.safe_load((EXP/'config.yaml').read_text(encoding='utf-8'))
    out = Path('experiments/chroma_rehber_teknik') if args.smoke else EXP
    if args.smoke:
        pilot.update(steps=2, window=64, batch_size=2, val_every=2)
    out.mkdir(parents=True, exist_ok=True)
    (out/'checkpoints').mkdir(exist_ok=True)
    log_path = out/'train.log'
    def log(text):
        line = f'{time.strftime("%H:%M:%S")} {text}'
        print(line, flush=True)
        with log_path.open('a', encoding='utf-8') as f:
            f.write(line+'\n')
    torch.set_num_threads(2)
    torch.manual_seed(pilot['seed'])
    np.random.seed(pilot['seed'])
    random.seed(pilot['seed'])
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda')
    while torch.cuda.mem_get_info()[0] < 2*1024**3:
        log('waiting for at least 2 GiB free GPU memory')
        time.sleep(15)
    source_hash = hashlib.sha256(Path(pilot['baseline']).read_bytes()).hexdigest()
    base = torch.load(pilot['baseline'], map_location='cpu', weights_only=False)
    cfg = base['config']
    cfg['data'] = {k:v for k,v in cfg['data'].items() if k != 'pitch_shift'}
    train_rows = load_split(cfg['data']['manifest'], 'train')
    all_val = load_split(cfg['data']['manifest'], 'validation')
    if args.smoke:
        train_rows = [r for r in train_rows if (Path(pilot['guide_dir'])/f"{r['track_id']}.npy").exists()][:4]
        val_rows = [r for r in all_val if (Path(pilot['guide_dir'])/f"{r['track_id']}.npy").exists()][:2]
    else:
        summary = json.loads((Path(pilot['guide_dir'])/'summary.json').read_text())
        manifest_hash = hashlib.sha256(Path(cfg['data']['manifest']).read_bytes()).hexdigest()
        if (summary['failed'] or summary['preview'] or summary['manifest_sha256'] != manifest_hash
                or summary['tracks'] != len(train_rows)+len(all_val)):
            raise ValueError('guide export incomplete or manifest changed')
        val_rows = select_validation(all_val)
    if not train_rows or len(val_rows) < 2:
        raise ValueError('not enough aligned guide records')
    shape = cfg['model']['levels'], cfg['model']['codebook_size'], pilot['window']
    train_set = GuidedTokenSequences(train_rows, cfg['data'], cfg['tag_vocab'], *shape, pilot['guide_dir'], True)
    val_set = GuidedTokenSequences(val_rows, cfg['data'], cfg['tag_vocab'], *shape, pilot['guide_dir'], False)
    weights = track_weights(train_rows, cfg['data']['style_balance_power'], cfg['data']['artist_balance_power'])
    sampler = WeightedRandomSampler(weights, num_samples=pilot['steps']*pilot['batch_size'], replacement=True)
    loader = DataLoader(train_set, batch_size=pilot['batch_size'], sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=pilot['batch_size'], num_workers=0)
    model = GuidedMusicTransformer(cfg['model'], len(cfg['tag_vocab']), pilot['adapter_width'])
    missing, unexpected = model.load_state_dict(base['model'], strict=False)
    if unexpected or not all(k.startswith('guide_adapter.') for k in missing):
        raise ValueError('baseline did not load exactly')
    del base
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith('guide_adapter.'))
    model.to(device).eval()
    optimizer = torch.optim.AdamW(model.guide_adapter.parameters(), lr=pilot['lr'], weight_decay=0.01)
    last_path = out/'checkpoints/last.pt'
    step, best = 0, math.inf
    if last_path.exists():
        old = torch.load(last_path, map_location='cpu', weights_only=False)
        if old['baseline_sha256'] != source_hash or old['pilot'] != pilot:
            raise ValueError('resume provenance differs')
        model.guide_adapter.load_state_dict(old['adapter'])
        optimizer.load_state_dict(old['optimizer'])
        step, best = old['step'], old['best']
    snapshot_code(str(out))
    resolved = dict(config=cfg, pilot=pilot, baseline_sha256=source_hash, train_tracks=len(train_rows),
                    validation_tracks=val_rows, test_used=False)
    (out/'config_resolved.yaml').write_text(yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False), encoding='utf-8')
    prereg = EXP/'on_kayit_karar_kurali.md'
    log(f'preregistration sha256={hashlib.sha256(prereg.read_bytes()).hexdigest()}')
    log(f'baseline_sha256={source_hash} train={len(train_rows)} val={len(val_rows)} '
        f'adapter_params={sum(p.numel() for p in model.guide_adapter.parameters())} base_frozen=True')
    started = time.time()
    initial = validate(model, val_loader, device)
    log('INITIAL '+json.dumps(initial))
    (out/'initial_validation.json').write_text(json.dumps(initial, indent=2))
    def save(path):
        tmp = Path(str(path)+'.tmp')
        torch.save(dict(adapter=model.guide_adapter.state_dict(), optimizer=optimizer.state_dict(), step=step,
                        best=best, config=cfg, pilot=pilot, baseline_sha256=source_hash), tmp)
        os.replace(tmp, path)
    history = []
    meter = []
    for batch in loader:
        if step >= pilot['steps']:
            break
        model.eval()
        model.guide_adapter.train()
        seq, tags, seconds, guide, valid = [x.to(device) for x in batch]
        rate = pilot['lr']*min(1., (step+1)/pilot['warmup_steps'])
        rate *= .5*(1+math.cos(math.pi*step/pilot['steps']))
        for group in optimizer.param_groups:
            group['lr'] = rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(seq[:, :, :-1], tags, seconds, guide, valid)
        loss = token_loss(logits, seq[:, :, 1:], model.size)[0]
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('non-finite pilot loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.guide_adapter.parameters(), 1.)
        optimizer.step()
        step += 1
        meter.append(float(loss.detach()))
        if step % 50 == 0 or step == pilot['steps']:
            log(f'[chroma] step {step}/{pilot["steps"]} | loss {np.mean(meter):.4f} | '
                f'elapsed {(time.time()-started)/60:.1f}min')
            meter = []
        if step % pilot['val_every'] == 0 or step == pilot['steps']:
            metrics = validate(model, val_loader, device)
            if metrics['guided'] < best:
                best = metrics['guided']
                save(out/'checkpoints/best.pt')
            save(last_path)
            record = dict(step=step, **metrics)
            history.append(record)
            (out/'validation_history.json').write_text(json.dumps(history, indent=2))
            log('VAL '+json.dumps(record))
    if step != pilot['steps']:
        raise RuntimeError('pilot ended before planned step budget')
    (out/'training_finished.json').write_text(json.dumps(dict(step=step, best=best, seconds=time.time()-started,
        adapter_only=True, base_frozen=True, test_used=False), indent=2))
    log(f'finished at step {step}, best pilot validation {best:.4f}; listening still required')


if __name__ == '__main__':
    main()
