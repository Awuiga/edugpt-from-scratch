from pathlib import Path
from itertools import islice

import torch
import yaml

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

with open('config.yaml', encoding = 'utf-8')as file:
    config = yaml.safe_load(file)

dataset_name = config['dataset_name']
dataset_config = config['dataset_config']
vocab_size = config['vocab_size']
seed = config['seed']
shuffle_buffer_size = config['shuffle_buffer_size']
train_documents = config['train_documents']
val_documents = config['val_documents']
test_documents = config['test_documents']
max_train_tokens = config['max_train_tokens']
max_val_tokens = config['max_val_tokens']
max_test_tokens = config['max_test_tokens']

dataset = load_dataset(
    dataset_name, dataset_config, split = 'train', streaming = True
)

dataset = dataset.shuffle(seed = seed, buffer_size = shuffle_buffer_size)

iterator = iter(dataset)

train_data = list(islice(iterator, train_documents))
val_data = list(islice(iterator, val_documents))
test_data = list(islice(iterator, test_documents))

def extract_texts(data):
    texts = []

    for article in data:
        text = article['text']
        if text.strip():
            texts.append(text)
    return texts

train_texts = extract_texts(train_data)
val_texts = extract_texts(val_data)
test_texts = extract_texts(test_data)

tokenizer = Tokenizer(BPE(unk_token = '[UNK]'))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space = False)
tokenizer.decoder = ByteLevelDecoder()

trainer = BpeTrainer(
    vocab_size = vocab_size,
    min_frequency = 2,
    special_tokens = ['[PAD]', '[UNK]', '[BOS]', '[EOS]'],
    initial_alphabet = ByteLevel.alphabet()
)

tokenizer.train_from_iterator(train_texts, trainer)
Path('data').mkdir(exist_ok = True)
tokenizer.save('data/tokenizer.json')

def encode_data(texts, tokenizer, max_tokens):
    ids = []
    eos_id = tokenizer.token_to_id('[EOS]')

    for text in texts:
        encoded = tokenizer.encode(text)
        ids.extend(encoded.ids)
        ids.append(eos_id)

        if max_tokens is not None and len(ids) >= max_tokens:
            break
    ids = ids[:max_tokens]
    ids = torch.tensor(ids, dtype = torch.long)
    return ids

train_ids = encode_data(
    train_texts,
    tokenizer,
    max_tokens = max_train_tokens
)
torch.save(train_ids, 'data/train_ids.pt')

val_ids = encode_data(
    val_texts,
    tokenizer, 
    max_tokens = max_val_tokens
)
torch.save(val_ids, 'data/val_ids.pt')

test_ids = encode_data(
    test_texts,
    tokenizer,
    max_tokens = max_test_tokens
)
torch.save(test_ids, 'data/test_ids.pt')

print(len(train_ids))
print(len(val_ids))
print(len(test_ids))