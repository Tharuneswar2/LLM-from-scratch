from data.dataset import LMDataset

dataset = LMDataset("data/processed", seq_len=1024, max_files=30)

x, y = dataset[0]
print(x.shape, y.shape)
print(x[:10])
print(y[:10])
