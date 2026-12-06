"""Fit and compare the note adapter on the seven human-reviewed excerpts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from src.data.token_dataset import FRAME_RATE, delayed_window
from src.models.guided_transformer import GuidedMusicTransformer, tensor_guide_window
from src.models.transformer import token_loss
from src.train.train_transformer import tag_ids


OUT = Path('experiments/nota_rehber_pilot')
DATA = Path('experiments/basic_pitch_secilen36')
BASE = Path('experiments/transformer_style10_ton_kaydirma/checkpoints/best.pt')
HOLDOUT = ('nota14_a99362', 'nota31_449f0c')
LOOKAHEAD = 8
FEATURES = 177  # 88 active pitches, 88 onsets, and an observed-note flag


def plan(steps):
    manifest = DATA / 'manifest.json'
    review = DATA / 'inceleme_sonucu.json'
    records = json.loads(manifest.read_text(encoding='utf-8'))['clips']
    reviewed = json.loads(review.read_text(encoding='utf-8'))
    previous = {r['id'] for r in records if r['human_line_match_confirmed']}
    if previous != set(HOLDOUT) or reviewed['answered'] != 8:
        raise ValueError('Unexpected review set')
    train = set(reviewed['confirmed_source_ids'])
    selected = [r for r in records if r['id'] in train | previous]
    if train & previous or len(train) != 5 or len(selected) != 7:
        raise ValueError('Expected five training and two held-out excerpts')
    if len({r['track_id'] for r in selected}) != 7 or any(r['source']['source_split'] != 'train' for r in selected):
        raise ValueError('Expected distinct source tracks from the original training split')
    experiment = dict(steps=steps, seed=19, lookahead_frames=LOOKAHEAD, features=FEATURES,
                      adapter_lr=0.001, baseline=str(BASE), train_ids=sorted(train), holdout_ids=list(HOLDOUT),
                      manifest_sha256=file_hash(manifest), review_sha256=file_hash(review),
                      baseline_sha256=file_hash(BASE), holdout_from_adapter_training_only=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'config.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != experiment:
        raise ValueError('This pilot directory already has a different experiment configuration')
    path.write_text(json.dumps(experiment, indent=2), encoding='utf-8')
    return experiment, selected


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_model(device):
    state = torch.load(BASE, map_location='cpu', weights_only=False)
    cfg = state['config']
    model = GuidedMusicTransformer(cfg['model'], len(cfg['tag_vocab']),
                                   guide_features=FEATURES, guide_lookahead=LOOKAHEAD)
    missing, unexpected = model.load_state_dict(state['model'], strict=False)
    if set(missing) != {f'guide_adapter.{k}' for k in model.guide_adapter.state_dict()} or unexpected:
        raise ValueError('Baseline checkpoint does not match the model')
    return model.to(device).eval(), cfg


def excerpt(record, cfg, device):
    frames, first = record['token_frames'], record['source_start_token']
    path = Path(cfg['data']['token_dir']) / (record['track_id'] + '.npy')
    tokens = np.load(path, mmap_mode='r')[:, first:first + frames]
    guide_path = Path('data/cache/basic_pitch_notes_v1') / (record['id'] + '_guide.npz')
    with np.load(guide_path) as data:
        guide = np.column_stack((data['active'], data['onset'], data['predicted_note_present'])).astype(np.float32)
    if (tokens.shape != (cfg['model']['levels'], frames) or guide.shape != (frames, FEATURES)
            or not guide.any() or not np.isfinite(guide).all()):
        raise ValueError(f'Invalid aligned data for {record["id"]}')
    tags = tag_ids([f'genre:{record["style"]}'], cfg['tag_vocab'], cfg['data']['max_tags']).to(device)
    return torch.from_numpy(tokens.astype(np.int64)).to(device), torch.from_numpy(guide)[None].to(device), tags


def predict_loss(model, tokens, guide, tags):
    device = tokens.device
    frames = tokens.shape[1]
    width = frames + model.levels - 1
    stream = delayed_window(tokens.cpu().numpy(), 0, width + 1, model.size, model.size + 1)
    seq = torch.from_numpy(stream)[None].to(device)
    seconds = torch.tensor([[0., frames / FRAME_RATE]], device=device)
    memory, valid = (None, None) if guide is None else tensor_guide_window(guide, 0, width + LOOKAHEAD, model.levels)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        logits = model(seq[:, :, :-1], tags, seconds, memory, valid)
    return token_loss(logits, seq[:, :, 1:], model.size)[0]


def train(steps):
    experiment, records = plan(steps)
    log_path = OUT / 'train.log'

    def log(line):
        print(line, flush=True)
        with log_path.open('a', encoding='utf-8') as stream:
            stream.write(line + '\n')

    torch.manual_seed(experiment['seed'])
    device = torch.device('cuda')
    model, cfg = load_model(device)
    model.requires_grad_(False)
    model.guide_adapter.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.guide_adapter.parameters(), lr=experiment['adapter_lr'])
    train_data, holdout_data = {}, {}
    for record in records:
        target = train_data if record['id'] in experiment['train_ids'] else holdout_data
        target[record['id']] = excerpt(record, cfg, device)
    with torch.no_grad():
        example = next(iter(train_data.values()))
        first = predict_loss(model, *example)
        without = predict_loss(model, example[0], None, example[2])
        torch.testing.assert_close(first, without, rtol=0, atol=1e-6)
    log(f'Initial guided and baseline loss match. Training {len(train_data)} excerpts for {steps} steps.')
    rng = np.random.default_rng(experiment['seed'])
    order = list(train_data)
    history, recent = [], []
    for step in range(1, steps + 1):
        if (step - 1) % len(order) == 0:
            rng.shuffle(order)
        tokens, guide, tags = train_data[order[(step - 1) % len(order)]]
        # Match the tag guidance branches used during generation.
        if rng.random() < .15:
            tags = torch.zeros_like(tags)
        optimizer.zero_grad(set_to_none=True)
        loss = predict_loss(model, tokens, guide, tags)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError('Non-finite training loss')
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.guide_adapter.parameters(), 1., error_if_nonfinite=True)
        if step == 1 and not bool(grad > 0):
            raise RuntimeError('Adapter received no gradient')
        optimizer.step()
        recent.append(float(loss.detach()))
        if step % 25 == 0 or step == steps:
            mean = float(np.mean(recent))
            history.append(dict(step=step, mean_training_loss=mean))
            log(f'Step {step}/{steps} | train loss {mean:.4f}')
            recent.clear()
    results = {}
    with torch.no_grad():
        for clip, (tokens, guide, tags) in holdout_data.items():
            other = next(value[1] for key, value in holdout_data.items() if key != clip)
            results[clip] = {label: float(predict_loss(model, tokens, condition, tags))
                             for label, condition in (('matched', guide), ('different', other), ('no_guide', None))}
    torch.save(dict(adapter=model.guide_adapter.state_dict(), config=experiment), OUT / 'adapter.pt.tmp')
    (OUT / 'adapter.pt.tmp').replace(OUT / 'adapter.pt')
    report = dict(step=steps, history=history, heldout_teacher_forced_loss=results)
    (OUT / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    log(json.dumps(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=300)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    train(args.steps)
