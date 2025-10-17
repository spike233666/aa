import torch
from torch.utils.data import Dataset, DataLoader
from models.tts.maskgct.maskgct_utils import *
import random

class T2SDataset(Dataset):
    def __init__(self, file_list, max_semantic_length=1500):
        """
        Args:
            csv_file (str): Path to the CSV file with phoneme IDs and semantic code paths.
            max_semantic_length (int): Maximum allowed length for the semantic code sequence.
        """

        self.max_semantic_length = max_semantic_length
        self.filtered_data = []
        with open(file_list) as f:
            lines = f.readlines()
            for line in lines:
                cs = line.strip().split('|')
                utt = cs[0]
                text = cs[4]

                language = 'zh'
                phoneme_ids = g2p_(text, language)[1]

                semantic_code = np.load("utts_semantic_codes/{}.npy".format(utt))
                if len(semantic_code) <= self.max_semantic_length:
                    self.filtered_data.append(
                        {
                            'phoneme_ids': phoneme_ids,
                            'semantic_code': semantic_code
                        }
                    )
        random.shuffle(self.filtered_data)

    def __len__(self):
        return len(self.filtered_data)

    def __getitem__(self, idx):
        # Retrieve the pre-loaded data
        sample = self.filtered_data[idx]
        phoneme_ids = torch.tensor(sample['phoneme_ids'], dtype=torch.long)
        semantic_code = torch.tensor(sample['semantic_code'], dtype=torch.long)

        return {
            'phoneme_ids': phoneme_ids,
            'semantic_code': semantic_code
        }


def collate_fn(batch):
    # batch = [item for item in batch if item is not None]
    # Extract phoneme_ids and semantic_code from each item
    phoneme_ids = [item['phoneme_ids'] for item in batch]
    semantic_codes = [item['semantic_code'] for item in batch]

    # Pad sequences
    phoneme_ids_padded = torch.nn.utils.rnn.pad_sequence(
        phoneme_ids, batch_first=True, padding_value=1023  # Padding index for phoneme IDs
    )
    semantic_codes_padded = torch.nn.utils.rnn.pad_sequence(
        semantic_codes, batch_first=True, padding_value=-1  # Padding index for semantic codes
    )

    # Create masks
    phone_mask = (phoneme_ids_padded != 1023).long()
    semantic_mask = (semantic_codes_padded != -1).long()
    phoneme_ids_padded = phoneme_ids_padded.masked_fill(1-phone_mask, 0)
    semantic_codes_padded = semantic_codes_padded.masked_fill(1-semantic_mask, 0)

    return {
        'phone_ids': phoneme_ids_padded,
        'phone_mask': phone_mask,
        'semantic_code': semantic_codes_padded,
        'semantic_mask': semantic_mask
    }
