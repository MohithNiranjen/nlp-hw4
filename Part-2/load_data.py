import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt')
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0

class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        '''
        Skeleton for the class for performing data processing for the T5 model.

        Some tips for implementation:
            * You should be using the 'google-t5/t5-small' tokenizer checkpoint to tokenize both
              the encoder and decoder output. 
            * You want to provide the decoder some beginning of sentence token. Any extra-id on the
              T5Tokenizer should serve that purpose.
            * Class behavior should be different on the test set.
        '''
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')
        self.bos_token_id = self.tokenizer.convert_tokens_to_ids('<extra_id_0>')
        self.eos_token_id = self.tokenizer.eos_token_id
        self.encoder_inputs, self.decoder_inputs, self.decoder_targets = self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        # Load natural language queries
        nl_path = os.path.join(data_folder, f'{split}.nl')
        nl_lines = load_lines(nl_path)

        # Prepend a task prefix for T5
        nl_lines = ['translate to SQL: ' + line for line in nl_lines]

        # Tokenize encoder inputs
        encoder_inputs = tokenizer(nl_lines, return_tensors=None, add_special_tokens=True)['input_ids']
        encoder_inputs = [torch.tensor(ids) for ids in encoder_inputs]

        if split == 'test':
            # No SQL targets for test set
            return encoder_inputs, None, None

        # Load SQL queries
        sql_path = os.path.join(data_folder, f'{split}.sql')
        sql_lines = load_lines(sql_path)

        # Tokenize decoder targets (SQL queries) with EOS
        sql_tokenized = tokenizer(sql_lines, return_tensors=None, add_special_tokens=True)['input_ids']

        decoder_inputs_list = []
        decoder_targets_list = []
        for sql_ids in sql_tokenized:
            # Decoder input: BOS + sql_ids (without the last token)
            dec_input = [self.bos_token_id] + sql_ids[:-1]
            # Decoder target: sql_ids (includes EOS at the end from tokenizer)
            dec_target = sql_ids
            decoder_inputs_list.append(torch.tensor(dec_input))
            decoder_targets_list.append(torch.tensor(dec_target))

        return encoder_inputs, decoder_inputs_list, decoder_targets_list

    def __len__(self):
        return len(self.encoder_inputs)

    def __getitem__(self, idx):
        if self.split == 'test':
            return self.encoder_inputs[idx], self.bos_token_id
        else:
            return (self.encoder_inputs[idx],
                    self.decoder_inputs[idx],
                    self.decoder_targets[idx],
                    self.bos_token_id)

def normal_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for training and evaluation with the
    development or validation set.
    '''
    encoder_ids_list = [item[0] for item in batch]
    decoder_inputs_list = [item[1] for item in batch]
    decoder_targets_list = [item[2] for item in batch]
    bos_token_id = batch[0][3]

    # Pad sequences
    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()
    decoder_inputs = pad_sequence(decoder_inputs_list, batch_first=True, padding_value=PAD_IDX)
    decoder_targets = pad_sequence(decoder_targets_list, batch_first=True, padding_value=PAD_IDX)

    # Initial decoder input (BOS token for each example in batch)
    initial_decoder_inputs = torch.full((len(batch), 1), bos_token_id, dtype=torch.long)

    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs

def test_collate_fn(batch):
    '''
    Collation function to perform dynamic padding for inference on the test set.
    '''
    encoder_ids_list = [item[0] for item in batch]
    bos_token_id = batch[0][1]

    encoder_ids = pad_sequence(encoder_ids_list, batch_first=True, padding_value=PAD_IDX)
    encoder_mask = (encoder_ids != PAD_IDX).long()
    initial_decoder_inputs = torch.full((len(batch), 1), bos_token_id, dtype=torch.long)

    return encoder_ids, encoder_mask, initial_decoder_inputs

def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader

def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")
    
    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, 'train.nl'))
    train_y = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_x = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y = load_lines(os.path.join(data_folder, 'dev.sql'))
    test_x = load_lines(os.path.join(data_folder, 'test.nl'))
    return train_x, train_y, dev_x, dev_y, test_x
