import os
import multiprocessing
from multiprocessing import Process

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

import environment
from homework2 import Hw2Env


def collect(idx, N, save_dir):
    # Use 8 actions to match HW2
    env = Hw2Env(n_actions=8, render_mode="offscreen")

    positions = torch.zeros(N, 2, dtype=torch.float)
    actions = torch.zeros(N, dtype=torch.uint8)
    imgs_before = torch.zeros(N, 3, 128, 128, dtype=torch.uint8)
    # We still collect imgs_after just so your PushingDataset doesn't break,
    # even though our new State VAE won't use them.
    imgs_after = torch.zeros(N, 3, 128, 128, dtype=torch.uint8)

    for i in range(N):
        env.reset()
        # In HW2, state() returns just the pixels, not (obj_pos, pixels)
        imgs_before[i] = env.state() * 255.0  # state() returns 0-1, so scale back for storage

        action_id = np.random.randint(8)  # HW2 has 8 actions
        env.step(action_id)

        # We can grab object position from the high_level_state if we need it
        hl_state = env.high_level_state()
        obj_pos = hl_state[2:4]

        positions[i] = torch.tensor(obj_pos)
        actions[i] = action_id
        imgs_after[i] = env.state() * 255.0

        if i % 10 == 0:
            print(f"thread {idx} at sample {i}")

    torch.save(positions, os.path.join(save_dir, f"positions_{idx}.pt"))
    torch.save(actions, os.path.join(save_dir, f"actions_{idx}.pt"))
    torch.save(imgs_before, os.path.join(save_dir, f"imgs_before_{idx}.pt"))
    torch.save(imgs_after, os.path.join(save_dir, f"imgs_after_{idx}.pt"))

class PushingDataset(Dataset):
    def __init__(self, data_dir):
        self.samples = []
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Directory {data_dir} does not exist.")

        i = 0
        while True:
            if not os.path.exists(os.path.join(data_dir, f"positions_{i}.pt")):
                break
            pos_data = torch.load(os.path.join(data_dir, f"positions_{i}.pt"))
            action_data = torch.load(os.path.join(data_dir, f"actions_{i}.pt"))
            img_data_before = torch.load(os.path.join(data_dir, f"imgs_before_{i}.pt"))
            img_data_after = torch.load(os.path.join(data_dir, f"imgs_after_{i}.pt"))

            for j in range(1, len(pos_data)):
                self.samples.append({
                    'img_before': img_data_before[j],
                    'action': action_data[j],
                    'pos_after': pos_data[j],
                    'img_after': img_data_after[j]
                })
            i += 1
        print(f"Loaded {len(self.samples)} samples from {data_dir}")
        print(self.samples[0]['img_before'].shape, self.samples[0]['action'].shape, self.samples[0]['pos_after'].shape,
              self.samples[0]['img_after'].shape)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        return {
            'img_before': sample['img_before'].float() / 255.0,
            'action': sample['action'],
            'pos_after': sample['pos_after'],
            'img_after': sample['img_after'].float() / 255.0
        }


if __name__ == "__main__":
    n_threads = 4

    # Train configurations
    train_directory = "DATA_SAMPLES"
    n_train_samples_per_thread = 2500

    # Test configurations
    test_directory = "TEST_DATA_SAMPLES"
    n_test_samples_per_thread = 200  # Usually you want a smaller fraction for testing

    tr_pospred_mlp = True
    tr_pospred_cnn = True
    tr_impred_vae = False

    multiprocessing.set_start_method('spawn', force=True)

    ### 1. Collect Training Data ###
    if not os.path.exists(train_directory):
        os.makedirs(train_directory)
        processes = []
        print("Starting training data collection...")
        for i in range(n_threads):
            p = Process(target=collect, args=(i, n_train_samples_per_thread + 1, train_directory))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
        print("Training data collection complete.")
    else:
        print(f"Found existing data in {train_directory}, skipping training collection.")

    ### 2. Collect Testing Data ###
    if not os.path.exists(test_directory):
        os.makedirs(test_directory)
        processes = []
        print("Starting testing data collection...")
        for i in range(n_threads):
            p = Process(target=collect, args=(i, n_test_samples_per_thread + 1, test_directory))
            p.start()
            processes.append(p)
        for p in processes:
            p.join()
        print("Testing data collection complete.")
    else:
        print(f"Found existing data in {test_directory}, skipping testing collection.")