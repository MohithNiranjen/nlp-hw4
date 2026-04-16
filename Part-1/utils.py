import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###
    text = example["text"]
    words = word_tokenize(text)
    new_words = []
    
    for word in words:
        # We target a fairly aggressive replacement rate (30%) to ensure we drop accuracy by >4 points.
        # We only replace alphabetic words to avoid messing up punctuation.
        if word.isalpha() and random.random() < 0.50:
            synsets = wordnet.synsets(word)
            if synsets:
                # Extract lemmas from the first synset (most common meaning)
                lemmas = synsets[0].lemmas()
                if lemmas:
                    # Choose a synonym that isn't the exact same word
                    valid_lemmas = [l.name() for l in lemmas if l.name().lower() != word.lower()]
                    if valid_lemmas:
                        synonym = random.choice(valid_lemmas)
                        # WordNet uses underscores for multi-word phrases, replace them with spaces
                        new_words.append(synonym.replace('_', ' '))
                        continue
                        
        # If no replacement was made, keep the original word
        new_words.append(word)
        
    # Reconstruct the string
    example["text"] = TreebankWordDetokenizer().detokenize(new_words)

    ##### YOUR CODE ENDS HERE ######

    return example
