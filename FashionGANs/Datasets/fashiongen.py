from __future__ import print_function

import h5py
from PIL import Image
from torch.utils.data import Dataset



class FashionGen(Dataset):
    def __init__(self, train_root, transform, dictionary, text_transform=True):
        self.transform = transform
        self.text_transform = text_transform
        self.train_root = train_root
        self.dictionary = dictionary
        self.f = h5py.File(train_root, 'r')
        self.images = self.f.get('input_image')
        self.descriptions = self.f.get('input_description')
        self.categories = self.f.get('input_category')
        self.input_productID = self.f.get('input_productID')
        self.index = self.f.get('index')
        self.input_matchedID = self.f.get('input_matchedID')
        self.input_name = self.f.get('input_name')
        self.n_samples = self.images.shape[0]

    def __getitem__(self, idx):
        # Load Dataset
        image = Image.fromarray(self.images[idx])
        #descriptions = self.descriptions[idx]
        categories = self.categories[idx]
        if self.transform and self.text_transform:
            batch = self.transform(image)
            category = f"{categories}"
            #description = f"{descriptions}"
            label = self._change_label(category, self.dictionary)

            return batch, label

        elif not self.text_transform:
            batch = self.transform(image)
            category = f"{categories}"
            label = category[3:-2]
            return batch, label

    def __len__(self):
        return self.n_samples

    @staticmethod
    def _change_label(label: str, label_map: dict):
        for i in label_map:
            if label[3:-2] == label_map[i]:
                return i