import ast
import json
import random
from datetime import datetime
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold, GroupKFold
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class CharacterCNN(nn.Module):
    def __init__(self, char_vocab_size, char_dim=30, filters=30, kernel_size=3, dropout=0.5):
        super().__init__()
        self.embedding = nn.Embedding(char_vocab_size, char_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.conv = nn.Conv1d(char_dim, filters, kernel_size, padding=kernel_size // 2)
        self.output_dim = filters

    def forward(self, chars, char_lengths):
        batch_size, seq_len, max_chars = chars.shape
        flat_chars = chars.reshape(-1, max_chars)
        flat_lengths = char_lengths.reshape(-1)
        emb = self.dropout(self.embedding(flat_chars)).transpose(1, 2)
        conv = torch.relu(self.conv(emb))
        positions = torch.arange(max_chars, device=chars.device).unsqueeze(0)
        valid = positions < flat_lengths.unsqueeze(1)
        conv = conv.masked_fill(~valid.unsqueeze(1), -1e4)
        pooled = conv.max(dim=2).values
        pooled = torch.where(flat_lengths.unsqueeze(1) > 0, pooled, torch.zeros_like(pooled))
        return pooled.reshape(batch_size, seq_len, self.output_dim)


class BiLSTMEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, dropout, embedding_matrix=None,
                 char_vocab_size=None, char_dim=30, char_filters=30, use_char=False):
        super().__init__()
        self.use_char = use_char
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if embedding_matrix is not None:
            with torch.no_grad():
                self.embedding.weight.copy_(embedding_matrix)
        self.input_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        input_dim = embedding_dim
        if use_char:
            self.char_cnn = CharacterCNN(char_vocab_size, char_dim, char_filters, 3, dropout)
            input_dim += char_filters
        self.lstm = nn.LSTM(input_dim, hidden_dim // 2, batch_first=True, bidirectional=True)
        self.output_dim = hidden_dim

    def forward(self, x, lengths, chars=None, char_lengths=None):
        word_emb = self.embedding(x)
        if self.use_char:
            char_emb = self.char_cnn(chars, char_lengths)
            word_emb = torch.cat([word_emb, char_emb], dim=-1)
        word_emb = self.input_dropout(word_emb)
        packed = pack_padded_sequence(word_emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=x.size(1))
        return self.output_dropout(output)


class CRF(nn.Module):
    def __init__(self, num_tags, labels, bio_constraints=True):
        super().__init__()
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        allowed_start = torch.ones(num_tags, dtype=torch.bool)
        allowed_trans = torch.ones(num_tags, num_tags, dtype=torch.bool)
        if bio_constraints:
            for j, tag in enumerate(labels):
                if tag.startswith('I-'):
                    allowed_start[j] = False
            for i, prev_tag in enumerate(labels):
                for j, curr_tag in enumerate(labels):
                    if curr_tag.startswith('I-') and prev_tag not in {f'B-{curr_tag[2:]}', f'I-{curr_tag[2:]}'}:
                        allowed_trans[i, j] = False
        self.register_buffer('allowed_start', allowed_start)
        self.register_buffer('allowed_trans', allowed_trans)

    def scores(self):
        transitions = self.transitions.masked_fill(~self.allowed_trans, -10000.0)
        start = self.start_transitions.masked_fill(~self.allowed_start, -10000.0)
        return transitions, start, self.end_transitions

    def log_partition(self, emissions, mask):
        emissions = emissions.float()
        transitions, start, end = self.scores()
        alpha = start + emissions[:, 0]
        for t in range(1, emissions.size(1)):
            scores = alpha.unsqueeze(2) + transitions.unsqueeze(0) + emissions[:, t].unsqueeze(1)
            next_alpha = torch.logsumexp(scores, dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), next_alpha, alpha)
        return torch.logsumexp(alpha + end, dim=1)

    def gold_score(self, emissions, tags, mask):
        emissions = emissions.float()
        transitions, start, end = self.scores()
        batch_size = tags.size(0)
        batch_idx = torch.arange(batch_size, device=tags.device)
        first = tags[:, 0]
        score = start[first] + emissions[batch_idx, 0, first]
        for t in range(1, tags.size(1)):
            prev_tags, curr_tags = tags[:, t - 1], tags[:, t]
            step = transitions[prev_tags, curr_tags] + emissions[batch_idx, t, curr_tags]
            score = score + step * mask[:, t]
        lengths = mask.long().sum(dim=1)
        last_tags = tags[batch_idx, lengths - 1]
        return score + end[last_tags]

    def neg_log_likelihood(self, emissions, tags, mask):
        return (self.log_partition(emissions, mask) - self.gold_score(emissions, tags, mask)).mean()

    def decode(self, emissions, mask):
        emissions = emissions.float()
        transitions, start, end = self.scores()
        results = []
        for i in range(emissions.size(0)):
            length = int(mask[i].sum().item())
            emit = emissions[i, :length]
            score = start + emit[0]
            history = []
            for t in range(1, length):
                next_score = score.unsqueeze(1) + transitions
                best_score, best_path = next_score.max(dim=0)
                score = best_score + emit[t]
                history.append(best_path)
            best_last = int((score + end).argmax().item())
            path = [best_last]
            for backpointer in reversed(history):
                best_last = int(backpointer[best_last].item())
                path.append(best_last)
            results.append(list(reversed(path)))
        return results


class NERModel(nn.Module):
    def __init__(self, vocab_size, num_tags, labels, embedding_dim=100, hidden_dim=200,
                 dropout=0.5, use_crf=False, embedding_matrix=None, char_vocab_size=None,
                 use_char=False, char_dim=30, char_filters=30):
        super().__init__()
        self.encoder = BiLSTMEncoder(vocab_size, embedding_dim, hidden_dim, dropout,
                                    embedding_matrix, char_vocab_size, char_dim,
                                    char_filters, use_char)
        self.classifier = nn.Linear(hidden_dim, num_tags)
        self.use_crf = use_crf
        if use_crf:
            self.crf = CRF(num_tags, labels, bio_constraints=True)

    def forward(self, x, lengths, chars=None, char_lengths=None):
        return self.classifier(self.encoder(x, lengths, chars, char_lengths))

    def loss(self, emissions, tags, mask):
        if self.use_crf:
            return self.crf.neg_log_likelihood(emissions.float(), tags, mask)
        losses = nn.functional.cross_entropy(emissions.float().reshape(-1, emissions.size(-1)),
                                             tags.reshape(-1), reduction='none')
        return (losses * mask.reshape(-1)).sum() / mask.sum()

    def decode(self, emissions, mask):
        if self.use_crf:
            return self.crf.decode(emissions, mask)
        predictions = emissions.argmax(dim=-1)
        return [predictions[i, :int(mask[i].sum())].tolist() for i in range(predictions.size(0))]

def get_baseparser():
    import argparse

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--csv", type=str, default="conll2003_all.csv")
    parser.add_argument("--mode", choices=["final", "cv", "ablation", "all"], default="final")
    parser.add_argument("--embedding-dim", type=int, default=100)
    parser.add_argument("--char-dim", type=int, default=30)
    parser.add_argument("--char-filters", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=200)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--glove", type=str, default="glove.6B.100d.txt")

    args, unknown = parser.parse_known_args()
    return args
class NERExperiment:
    def __init__(self, args=None, records=None):
        self.args = args or get_baseparser()
        self.records = records or []
        requested_output_dir = getattr(args, 'output_dir', 'ner_experiment_outputs')
        base_output_dir = Path(requested_output_dir).expanduser().resolve()
        run_stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        self.output_dir = base_output_dir / f'run_{run_stamp}'
        self.output_dir.mkdir(parents=True, exist_ok=False)
        print(f'File will be saved in：{self.output_dir}')
        self.vocab = {}
        self.lower_lookup = {}
        self.char_vocab = {}
        self.label_map = {}
        self.labels = []
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.train_data = []
        self.dev_data = []
        self.test_data = []

    def set_seed(self, seed=None):
        seed = self.args.seed if seed is None else seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def parse_array(value):
        if isinstance(value, (list, tuple)):
            return list(value)
        if pd.isna(value):
            return []
        value = str(value)
        try:
            return json.loads(value)
        except Exception:
            try:
                return ast.literal_eval(value)
            except Exception:
                return value.split()

    def load_data(self, path=None):
        path = path or self.args.csv
        df = pd.read_csv(path)
        required = {'split', 'tokens', 'ner_tags'}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f'CSV : {sorted(missing)}')
        records = []
        for i, row in df.iterrows():
            tokens = [str(x) for x in self.parse_array(row['tokens'])]
            tags = [str(x) for x in self.parse_array(row['ner_tags'])]
            if not tokens or len(tokens) != len(tags):
                raise ValueError(f' {i} : {len(tokens)} vs {len(tags)}')
            group = str(row['document_id']) if 'document_id' in df.columns and pd.notna(row['document_id']) else None
            records.append({'tokens': tokens, 'tags': tags,
                            'split': str(row['split']).strip().lower(), 'group': group})
        self.records = records
        return self.records

    def prepare_split(self, split_names, records=None):
        records = self.records if records is None else records
        return [r for r in records if r['split'] in set(split_names)]

    def build_vocab(self, records, min_freq=1):
        counts = Counter(token for record in records for token in record['tokens'])
        self.vocab = {'<PAD>': 0, '<UNK>': 1}
        for word, count in counts.items():
            if count >= min_freq:
                self.vocab[word] = len(self.vocab)
        self.build_lower_lookup()
        return self.vocab

    def build_lower_lookup(self, vocab=None):
        vocab = self.vocab if vocab is None else vocab
        lookup = {}
        for word, idx in vocab.items():
            if word not in {'<PAD>', '<UNK>'}:
                lookup.setdefault(word.lower(), idx)
        for word, idx in vocab.items():
            if word not in {'<PAD>', '<UNK>'} and word == word.lower():
                lookup[word] = idx
        if vocab is self.vocab:
            self.lower_lookup = lookup
        return lookup

    def build_char_vocab(self, records):
        chars = {c for record in records for token in record['tokens'] for c in token}
        self.char_vocab = {'<PAD>': 0, '<UNK>': 1, **{c: i + 2 for i, c in enumerate(sorted(chars))}}
        return self.char_vocab

    def build_label_map(self, records):
        labels = sorted({tag for record in records for tag in record['tags']})
        if 'O' not in labels:
            labels.append('O')
        self.label_map = {tag: i for i, tag in enumerate(labels)}
        self.labels = [None] * len(self.label_map)
        for tag, idx in self.label_map.items():
            self.labels[idx] = tag
        return self.label_map

    def encode_records(self, records):
        if not self.vocab or not self.char_vocab or not self.label_map:
            raise RuntimeError(' build_vocab、build_char_vocab build_label_map')
        encoded = []
        for record in records:
            word_ids = [self.vocab.get(t, self.lower_lookup.get(t.lower(), 1)) for t in record['tokens']]
            char_ids = [[self.char_vocab.get(c, 1) for c in token] or [1] for token in record['tokens']]
            tag_ids = [self.label_map[t] for t in record['tags']]
            encoded.append((word_ids, char_ids, tag_ids, record['tags']))
        return encoded

    def prepare_data(self, train_raw, dev_raw=None, test_raw=None):
        self.validate_bio(train_raw + (dev_raw or []) + (test_raw or []))
        self.build_vocab(train_raw)
        self.build_char_vocab(train_raw)
        self.build_label_map(train_raw)
        self.train_data = self.encode_records(train_raw)
        self.dev_data = self.encode_records(dev_raw) if dev_raw is not None else []
        self.test_data = self.encode_records(test_raw) if test_raw is not None else []
        return self.train_data, self.dev_data, self.test_data

    def make_batch(self, samples, device=None, use_char=True):
        device = self.device if device is None else device
        if not samples:
            raise ValueError('Cannot create a batch from an empty sample list.')
        lengths = torch.tensor([len(s[0]) for s in samples], dtype=torch.long)
        batch_size, max_len = len(samples), int(lengths.max())
        x = torch.zeros(batch_size, max_len, dtype=torch.long)
        y = torch.zeros(batch_size, max_len, dtype=torch.long)
        mask = torch.arange(max_len).unsqueeze(0) < lengths.unsqueeze(1)
        for i, (word_ids, _, tag_ids, _) in enumerate(samples):
            n = len(word_ids)
            x[i, :n] = torch.as_tensor(word_ids, dtype=torch.long)
            y[i, :n] = torch.as_tensor(tag_ids, dtype=torch.long)
        chars, char_lengths = None, None
        if use_char:
            max_char_len = max(len(ids) for sample in samples for ids in sample[1])
            chars = torch.zeros(batch_size, max_len, max_char_len, dtype=torch.long)
            char_lengths = torch.zeros(batch_size, max_len, dtype=torch.long)
            for i, (_, char_ids, _, _) in enumerate(samples):
                for j, ids in enumerate(char_ids):
                    n = len(ids)
                    if n:
                        chars[i, j, :n] = torch.as_tensor(ids, dtype=torch.long)
                        char_lengths[i, j] = n
        return (x.to(device), y.to(device), mask.to(device), lengths,
                chars.to(device) if use_char else None,
                char_lengths.to(device) if use_char else None)

    def load_glove(self, vocab=None, path=None, embedding_dim=None):
        vocab = self.vocab if vocab is None else vocab
        path = path or self.args.glove
        embedding_dim = embedding_dim or self.args.embedding_dim
        lower_lookup = self.build_lower_lookup(vocab)
        if not path or not Path(path).is_file():
            raise FileNotFoundError(f'GloVe : {path}')
        matrix = np.random.normal(0, 0.05, (len(vocab), embedding_dim)).astype(np.float32)
        matrix[0] = 0
        found = set()
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                parts = line.rstrip().split()
                if len(parts) != embedding_dim + 1:
                    continue
                word = parts[0]
                idx = vocab.get(word, lower_lookup.get(word.lower()))
                if idx is None or idx in found:
                    continue
                try:
                    matrix[idx] = np.asarray(parts[1:], dtype=np.float32)
                    found.add(idx)
                except ValueError:
                    continue
        matrix[0] = 0
        denominator = max(1, len(vocab) - 2)
        coverage = len(found) / denominator
        print(f'GloVe coverage: {len(found)}/{denominator} ({coverage:.2%})')
        if not found:
            raise ValueError('GloVe  embedding_dim。')
        return torch.tensor(matrix), coverage

    @staticmethod
    def extract_entities(tags):
        entities, start, entity_type = set(), None, None
        for i, tag in enumerate(list(tags) + ['O']):
            if '-' in tag:
                prefix, typ = tag.split('-', 1)
            else:
                prefix, typ = 'O', None
            if prefix == 'B' or (prefix == 'I' and typ != entity_type):
                if start is not None:
                    entities.add((start, i - 1, entity_type))
                start, entity_type = i, typ
            elif prefix == 'O' or prefix not in {'B', 'I'}:
                if start is not None:
                    entities.add((start, i - 1, entity_type))
                start, entity_type = None, None
        return entities

    def entity_metrics(self, gold_sequences, pred_sequences):
        correct = predicted = gold = 0
        for gold_tags, pred_tags in zip(gold_sequences, pred_sequences):
            gold_set = self.extract_entities(gold_tags)
            pred_set = self.extract_entities(pred_tags)
            correct += len(gold_set & pred_set)
            predicted += len(pred_set)
            gold += len(gold_set)
        precision = correct / predicted if predicted else 0.0
        recall = correct / gold if gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return precision, recall, f1

    def validate_bio(self, records):
        allowed_prefixes = {'B', 'I', 'O'}
        for row_idx, record in enumerate(records):
            previous_type = None
            for pos, tag in enumerate(record['tags']):
                if tag == 'O':
                    previous_type = None
                    continue
                if '-' not in tag:
                    raise ValueError(f' {tag!r}， {row_idx}  {pos}')
                prefix, entity_type = tag.split('-', 1)
                if prefix not in allowed_prefixes or not entity_type:
                    raise ValueError(f' {tag!r}， {row_idx}  {pos}')
                if prefix == 'I' and previous_type != entity_type:
                    raise ValueError(f' BIO ：{tag}  {entity_type}， {row_idx}  {pos}。。')
                previous_type = entity_type if prefix in {'B', 'I'} else None

    def predict(self, model, records, batch_size=None, use_char=False, return_sequences=False):
        batch_size = batch_size or self.args.batch_size
        model.eval()
        gold_sequences, pred_sequences = [], []
        with torch.inference_mode():
            for start in range(0, len(records), batch_size):
                x, y, mask, lengths, chars, char_lengths = self.make_batch(
                    records[start:start + batch_size], self.device, use_char)
                emissions = model(x, lengths, chars, char_lengths)
                predictions = model.decode(emissions, mask)
                gold_ids = y.cpu().tolist()
                lengths_list = lengths.tolist()
                for i, pred in enumerate(predictions):
                    n = lengths_list[i]
                    gold_sequences.append([self.labels[k] for k in gold_ids[i][:n]])
                    pred_sequences.append([self.labels[k] for k in pred])
        metrics = self.entity_metrics(gold_sequences, pred_sequences)
        return (metrics, gold_sequences, pred_sequences) if return_sequences else metrics

    def train_model(self, train_records, dev_records, use_crf, embedding_type,
                    use_char=False, seed=None, hidden_dim=None, learning_rate=None,
                    optimizer_name=None, preloaded_embedding=None, preloaded_coverage=None):
        seed = self.args.seed if seed is None else seed
        self.set_seed(seed)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        hidden_dim = hidden_dim or self.args.hidden_dim
        learning_rate = learning_rate or self.args.lr
        optimizer_name = optimizer_name or self.args.optimizer
        embedding_matrix, coverage = None, 0.0
        if embedding_type == 'glove':
            if preloaded_embedding is not None:
                embedding_matrix, coverage = preloaded_embedding, preloaded_coverage
            else:
                embedding_matrix, coverage = self.load_glove()
        model = NERModel(len(self.vocab), len(self.label_map), self.labels,
                         self.args.embedding_dim, hidden_dim, self.args.dropout,
                         use_crf, embedding_matrix, len(self.char_vocab), use_char,
                         self.args.char_dim, self.args.char_filters).to(self.device)
        if optimizer_name == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
            scheduler = None
        elif optimizer_name == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: 1 / (1 + 0.05 * epoch))
        else:
            raise ValueError('optimizer  adam  sgd')
        use_amp = self.device.type == 'cuda'
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        best_f1, best_epoch, best_state = -1.0, 0, None
        patience_count = 0
        print(f'Training device: {self.device} | AMP: {use_amp}')
        for epoch in range(1, self.args.epochs + 1):
            model.train()
            order = list(range(len(train_records)))
            random.shuffle(order)
            total_loss, total_examples = 0.0, 0
            for start in range(0, len(order), self.args.batch_size):
                indices = order[start:start + self.args.batch_size]
                batch_records = [train_records[i] for i in indices]
                x, y, mask, lengths, chars, char_lengths = self.make_batch(batch_records, self.device, use_char)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                    emissions = model(x, lengths, chars, char_lengths)
                # Keep CRF dynamic programming and loss calculation in FP32 for numerical stability.
                loss = model.loss(emissions.float(), y, mask)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), self.args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.detach().item() * len(batch_records)
                total_examples += len(batch_records)
            if scheduler is not None:
                scheduler.step()
            precision, recall, dev_f1 = self.predict(model, dev_records, use_char=use_char)
            avg_loss = total_loss / max(1, total_examples)
            current_lr = optimizer.param_groups[0]['lr']
            print(f'Epoch {epoch:02d} | loss={avg_loss:.4f} | lr={current_lr:.6g} | dev_P={precision:.4f} | dev_R={recall:.4f} | dev_F1={dev_f1:.4f}')
            if dev_f1 > best_f1:
                best_f1, best_epoch = dev_f1, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
            if patience_count >= self.args.patience:
                print('Early stopping.')
                break
        if best_state is None:
            raise RuntimeError(' checkpoint。')
        model.load_state_dict(best_state)
        return model, best_f1, best_epoch, coverage

    @staticmethod
    def save_result_row(row, path):
        file_exists = Path(path).exists()
        pd.DataFrame([row]).to_csv(path, mode='a' if file_exists else 'w',
                                   header=not file_exists, index=False)

    def run_cv(self, records=None):
        records = self.records if records is None else records
        if not records:
            raise ValueError('No records available for cross-validation.')
        cv_raw = self.prepare_split({'train', 'validation', 'dev'}, records)
        if len(cv_raw) < 5:
            raise ValueError('5-fold CV  5 。')

        groups = [record.get('group') for record in cv_raw]
        has_groups = all(group is not None for group in groups)
        if has_groups:
            if len(set(groups)) < 5:
                raise ValueError('GroupKFold  5  document_id。')
            splitter = GroupKFold(n_splits=5)
            splits = splitter.split(cv_raw, groups=groups)
            cv_strategy = 'GroupKFold'
        else:
            print('Warning: document_id ， sentence-level KFold， GroupKFold。')
            splitter = KFold(n_splits=5, shuffle=True, random_state=self.args.seed)
            splits = splitter.split(cv_raw)
            cv_strategy = 'KFold'

        cv_results_path = self.output_dir / 'cv_results.csv'
        cv_summary_path = self.output_dir / 'cv_summary.csv'
        results = []
        configs = [
            ('BiLSTM-Softmax', 'random', False),
            ('BiLSTM-CRF', 'random', True),
            ('BiLSTM-Softmax', 'glove', False),
            ('BiLSTM-CRF', 'glove', True)
        ]

        for fold, (train_idx, dev_idx) in enumerate(splits, 1):
            train_raw = [cv_raw[i] for i in train_idx]
            dev_raw = [cv_raw[i] for i in dev_idx]
            self.prepare_data(train_raw, dev_raw)
            print(f'\n========== Fold {fold}/5 | train={len(self.train_data)} | dev={len(self.dev_data)} | {cv_strategy} =========')
            glove_matrix, glove_coverage = self.load_glove()

            for model_name, embedding_type, use_crf in configs:
                pretrained = glove_matrix if embedding_type == 'glove' else None
                coverage = glove_coverage if embedding_type == 'glove' else None
                _, best_dev, best_epoch, coverage = self.train_model(
                    self.train_data, self.dev_data, use_crf, embedding_type,
                    use_char=False, seed=self.args.seed + fold,
                    optimizer_name='adam', preloaded_embedding=pretrained,
                    preloaded_coverage=coverage)
                row = {'fold': fold, 'cv_strategy': cv_strategy, 'model': model_name,
                       'embedding': embedding_type, 'best_epoch': best_epoch,
                       'glove_coverage': coverage, 'dev_f1': best_dev}
                results.append(row)
                self.save_result_row(row, cv_results_path)

        df = pd.DataFrame(results)
        summary = df.groupby(['model', 'embedding'])['dev_f1'].agg(['mean', 'std']).reset_index()
        summary.to_csv(cv_summary_path, index=False)
        print('\n5-fold summary:')
        print(summary.to_string(index=False))
        return df, summary

    
    def run_final_test(self, records=None, model_name='BiLSTM-CharCNN-CRF',
                    embedding_type='glove', use_crf=True, use_char=True,
                    learning_rate=0.0005, hidden_dim=200):
        records = self.records if records is None else records

        train_raw = self.prepare_split({'train'}, records)
        dev_raw = self.prepare_split({'validation', 'dev'}, records)
        test_raw = self.prepare_split({'test'}, records)

        if not train_raw or not dev_raw or not test_raw:
            raise ValueError('CSV  train、validation/dev  test  split。')

        self.prepare_data(train_raw, dev_raw, test_raw)

        old_lr = self.args.lr
        old_hidden_dim = self.args.hidden_dim

        try:
            self.args.lr = learning_rate
            self.args.hidden_dim = hidden_dim

            print(f'\n===== Final Test: {model_name} | {embedding_type} =====')
            print(f'CharCNN={use_char} | CRF={use_crf} | Adam')
            print(f'Learning rate={learning_rate} | Hidden dim={hidden_dim}')

            model, best_dev, best_epoch, coverage = self.train_model(
                self.train_data, self.dev_data, use_crf, embedding_type,
                use_char=use_char, seed=self.args.seed, optimizer_name='adam'
            )

            (precision, recall, test_f1), gold, pred = self.predict(
                model, self.test_data, use_char=use_char, return_sequences=True
            )

            row = {
                'selected_by': 'Ablation-selected configuration',
                'model': model_name,
                'embedding': embedding_type,
                'char_cnn': use_char,
                'use_crf': use_crf,
                'optimizer': 'adam',
                'learning_rate': learning_rate,
                'hidden_dim': hidden_dim,
                'best_dev_f1': best_dev,
                'best_epoch': best_epoch,
                'glove_coverage': coverage,
                'test_precision': precision,
                'test_recall': recall,
                'test_f1': test_f1
            }

            pd.DataFrame([row]).to_csv(
                self.output_dir / 'final_test_results.csv', index=False
            )

            config = vars(self.args).copy()
            config.update({
                'lr': learning_rate,
                'hidden_dim': hidden_dim
            })

            torch.save({
                'model_state': model.state_dict(),
                'vocab': self.vocab,
                'char_vocab': self.char_vocab,
                'label_map': self.label_map,
                'config': config,
                'use_char': use_char,
                'use_crf': use_crf,
                'embedding': embedding_type
            }, self.output_dir / 'final_model.pt')

            pd.DataFrame({
                'gold': [' '.join(x) for x in gold],
                'prediction': [' '.join(x) for x in pred]
            }).to_csv(self.output_dir / 'final_predictions.csv', index=False)

            print(f'TEST P={precision:.4f} R={recall:.4f} F1={test_f1:.4f}')
            return pd.DataFrame([row])

        finally:
            self.args.lr = old_lr
            self.args.hidden_dim = old_hidden_dim


    def run_all(self, records=None):
        cv_results, cv_summary = self.run_cv(records)
        ablation_results = self.run_ablation(records)
        final_results = self.run_final_test(cv_summary, records)
        print(f'\n。：{self.output_dir}')
        return {'cv_results': cv_results, 'cv_summary': cv_summary,
                'ablation_results': ablation_results, 'final_test_results': final_results,
                'output_dir': self.output_dir}

    def run_ablation(self, records=None):
        records = self.records if records is None else records
        train_raw = self.prepare_split({'train'}, records)
        dev_raw = self.prepare_split({'validation', 'dev'}, records)
        if not train_raw or not dev_raw:
            raise ValueError('Ablation  train  validation/dev split。')
        self.prepare_data(train_raw, dev_raw)
        experiments = [
            {'name': 'baseline', 'lr': self.args.lr, 'hidden': self.args.hidden_dim},
            {'name': 'lr_0.0005', 'lr': 0.0005, 'hidden': self.args.hidden_dim},
            {'name': 'hidden_128', 'lr': self.args.lr, 'hidden': 128},
            {'name': 'hidden_256', 'lr': self.args.lr, 'hidden': 256}
        ]
        ablation_results_path = self.output_dir / 'ablation_results.csv'
        for exp in experiments:
            print(f"\n===== Ablation: {exp['name']} =====")
            _, best_dev, best_epoch, coverage = self.train_model(
                self.train_data, self.dev_data, use_crf=True, embedding_type='glove',
                use_char=True, seed=self.args.seed, learning_rate=exp['lr'],
                hidden_dim=exp['hidden'], optimizer_name='adam')
            row = {'experiment': exp['name'], 'learning_rate': exp['lr'],
                   'hidden_dim': exp['hidden'], 'architecture': 'GloVe+CharCNN+BiLSTM-CRF',
                   'optimizer': 'adam',
                   'best_epoch': best_epoch, 'best_dev_f1': best_dev,
                   'glove_coverage': coverage}
            self.save_result_row(row, ablation_results_path)
        result_df = pd.read_csv(ablation_results_path)
        print(result_df.to_string(index=False))
        return result_df
