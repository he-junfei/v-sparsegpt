import os
import json
import random
import torch
from sklearn.model_selection import train_test_split


class CustomDataset:
    def __init__(self, root_dir, test_size=0.2, random_state=None, sample_ratio=None):
        self.root_dir = root_dir
        self.data = []
        self.train_data = []
        self.test_data = []
        self.test_size = test_size
        self.random_state = random_state
        self.sample_ratio = sample_ratio
        self.load_data()
        if self.sample_ratio:
            self.sample_data(self.sample_ratio)
        self.train_test_split()

    def load_data(self):
        for subdir, _, files in os.walk(self.root_dir):
            for file_name in files:
                file_path = os.path.join(subdir, file_name)
                with open(file_path, 'r', encoding='utf-8') as file:
                    for line in file:
                        try:
                            data_entry = json.loads(line.strip())
                            self.data.append(data_entry)
                        except json.JSONDecodeError:
                            print(f"Error decoding JSON in file {file_path}: {line.strip()}")

    def sample_data(self, sample_ratio):
        """
        在 self.data 上按照给定比例随机采样
        """
        if not (0 < sample_ratio <= 1):
            raise ValueError(f"Sample ratio {sample_ratio} must be between 0 and 1.")

        sample_size = int(len(self.data) * sample_ratio)
        random.seed(self.random_state)  # 确保采样结果可复现
        self.data = random.sample(self.data, sample_size)

    def train_test_split(self):
        self.train_data, self.test_data = train_test_split(
            self.data,
            test_size=self.test_size,
            random_state=self.random_state
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index]

    def get_by_id(self, doc_id):
        return next((item for item in self.data if item.get('id') == doc_id), None)

    def get_data(self):
        return self.data

    def get_train_data(self):
        return self.train_data

    def get_test_data(self):
        return self.test_data


def get_clue(nsamples, seed, seqlen, tokenizer):
    data_dir = 'wiki_zh_2019/wiki_zh/AA'
    dataset = CustomDataset(data_dir, random_state=seed)
    traindata = dataset.get_train_data()
    valdata = dataset.get_test_data()

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    input_id_list = []
    for _ in range(1100):
        input_ids = tokenizer(valdata[_]['text'], return_tensors='pt')['input_ids']
        input_id_list.append(input_ids)

    valenc = torch.cat(input_id_list, dim=1)
    valenc = valenc[:, :(256 * seqlen)]

    class TokenizerWrapper:
        def __init__(self, input_ids):
            self.input_ids = input_ids

    valenc = TokenizerWrapper(valenc)

    return trainloader, valenc


if __name__ == '__main__':
    root_dir = 'wiki_zh_2019'
    dataset = CustomDataset(root_dir, sample_ratio=0.01)
    data = dataset.get_data()
    train_data = dataset.get_train_data()
    test_data = dataset.get_test_data()
    print(data[0])
