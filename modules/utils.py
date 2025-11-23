import os
import torch
import time
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader,Dataset,random_split



# demo_train
class Data_set(Dataset):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.len = len(data)

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return self.len


def HAD100_reader(data_path, device):
    data = []
    for root, dirs, files in os.walk(data_path):
        for each in files:
            real_path = (os.path.join(root, each))
            real_data = np.load(real_path, allow_pickle=True)
            real_data = torch.Tensor(real_data).to(device)
            norm_real_data = norm_min_max(real_data)
            data.append(norm_real_data)
        data = torch.stack(data,dim=0)
    torch.manual_seed(64)
    train_size = int(0.7*len(data))
    train_dataset,_ = random_split(data, [train_size, len(data)-train_size])
    train_data = data[train_dataset.indices]
    return train_data


def build_data_loader(data, batch_size, shuffle=True):
    data = torch.reshape(data,[-1,1,data.shape[3]])
    dataset = Data_set(data)
    data_loader = DataLoader(dataset,batch_size,shuffle)
    return data_loader
    

def data_augment(ori_data, ratio_range, N):
    num = N - ori_data.shape[0]
    if num > 0:
        factor = num // ori_data.shape[0]
    else:
        factor = 0
    [batch, in_ch, seq_len] = ori_data.shape
    data_2d = torch.reshape(ori_data,(-1,seq_len))
    eps = 1e-8
    aug_data = []
    for start, end in ratio_range:
        torch.manual_seed(100)
        ratio_list = torch.rand(factor).to(ori_data.device) * (end - start) + start
        for i, ratio in enumerate(ratio_list):
            num_erase = int(ratio*seq_len)
            new_data = data_2d
            indices = torch.randint(low=0,high=seq_len-1,size=(num_erase,),generator=torch.manual_seed(i)).to(ori_data.device)
            new_data[:,indices] = torch.clamp(ratio * data_2d[:,indices] +  get_noise(data_2d[:,indices], mean=0, std=0.01), min=eps, max=1-eps)
            aug_data.append(new_data)
    aug_data = torch.stack(aug_data,dim=0)
    aug_data = torch.reshape(aug_data,[-1, in_ch, seq_len])
    aug_data = torch.cat([ori_data,aug_data],dim=0)
    new_data = aug_data
    new_data = torch.clamp(aug_data +  get_noise(aug_data, mean=0, std=0.01), min=eps, max=1-eps)
    return new_data


def get_noise(data, mean=0, std=0.01):
    rd = torch.randn_like(data).to(data.device)
    noise = rd*std + mean
    return noise


# demo_detec
def detec(model, data_patches):
    start = time.time()
    with torch.no_grad():
        out_patches = []
        for i in range(len(data_patches)):
            data_patch = data_patches[i]
            if data_patch != None:
                tmp_out_patches = []
                [num_rows, num_cols, patch_size_h, patch_size_w, bands] = data_patch.shape
                num_patch = num_rows*num_cols
                data_patch = torch.reshape(data_patch,(num_patch,patch_size_h, patch_size_w, bands))
                for j in range(num_patch):
                    patch = data_patch[j]
                    data = torch.reshape(patch,[-1,1,patch.shape[-1]])
                    out,_ = model(data)
                    out = torch.reshape(out,[patch_size_h, patch_size_w])
                    tmp_out_patches.append(out)
                tmp_out_patches = torch.stack(tmp_out_patches,dim=0)
                tmp_out_patches = torch.reshape(tmp_out_patches,(num_rows, num_cols, patch_size_h, patch_size_w))
            else:
                tmp_out_patches = None
            out_patches.append(tmp_out_patches)
    print('detec_time:', time.time()-start)
    return out_patches


def data_reader(data_path, device):
    mat_contents = sio.loadmat(data_path)
    data_3d = mat_contents['data'].astype(float)
    map = mat_contents['map'].astype(int)
    data_3d = torch.FloatTensor(data_3d).to(device)
    map = torch.FloatTensor(map).to(device)
    return data_3d, map


def norm_min_max(data_3d):
    [height, width, bands] = data_3d.shape
    data_2d = data_3d.reshape(height*width, bands)
    mean_data_2d = torch.mean(data_2d,dim=0)
    data_2d = torch.sub(data_2d,mean_data_2d)
    minX, minId = torch.min(data_2d, dim=0, keepdim=True)
    maxX, maxId = torch.max(data_2d, dim=0, keepdim=True)
    norm_data_2d = (data_2d-minX) / (maxX-minX)
    norm_data_3d = norm_data_2d.reshape(height, width, bands)
    return norm_data_3d


def data_loader(args, data_path, device):
    data_3d, gt = data_reader(data_path,device)
    norm_data_3d = norm_min_max(data_3d)
    detec_data_patches = detec_split_patches(norm_data_3d, args.detec_patch_size)
    image_heigt, image_width, _ = norm_data_3d.shape
    image_shape = [image_heigt, image_width]
    return detec_data_patches, image_shape, norm_data_3d, gt


def detec_split_patches(image, patch_size):
    height, width, bands = image.shape
    num_rows = height // patch_size[0]
    num_cols = width // patch_size[1]
    patches = image.unfold(0, patch_size[0], patch_size[0]).unfold(1, patch_size[1], patch_size[1])
    patches = patches.permute(0,1,3,4,2)
    if height % patch_size[0] != 0 or width % patch_size[1] != 0:
        remaining_height = height % patch_size[0]
        remaining_width = width % patch_size[1]
        end_row_idx = num_rows * patch_size[0]
        right_patch = image[:end_row_idx, -remaining_width:, :]
        right_patch = torch.unsqueeze(torch.unsqueeze(right_patch,dim=0),dim=0)
        bottom_patch = image[-remaining_height:, :, :]
        bottom_patch = torch.unsqueeze(torch.unsqueeze(bottom_patch,dim=0),dim=0)
    else:
        right_patch = None
        bottom_patch = None
    return patches, right_patch, bottom_patch


def merge_patches_2d(detec_patches, image_shape):
    [patches, right_patch, bottom_patch] = detec_patches
    [num_rows, num_cols, patch_height, patch_width] = patches.shape
    height, width = image_shape
    merged_image = torch.zeros((height, width))
    if height % patch_height != 0 or width % patch_width != 0:
        remaining_height = height % patch_height
        remaining_width = width % patch_width
        end_h_idx = num_rows * patch_height
        merged_image[ :end_h_idx, -remaining_width:] = torch.reshape(right_patch,[right_patch.shape[2],right_patch.shape[3]])
        merged_image[ -remaining_height:, :] = torch.reshape(bottom_patch,[bottom_patch.shape[2],bottom_patch.shape[3]])
    for i in range(num_rows):
        for j in range(num_cols):
            tmp_patch = patches[i,j,:,:]
            merged_image[i*patch_height:(i+1)*patch_height, j*patch_width:(j+1)*patch_width] = tmp_patch
    return merged_image


class Metrics:
    def AUC_metrics(mask, pred):
        mask = mask.cpu().flatten()
        pred = pred.cpu().flatten()
        fpr, tpr, threshold = roc_curve(mask,pred)
        inf_indices = np.isinf(threshold)
        threshold = threshold[~inf_indices]
        threshold = (threshold-min(threshold))/(max(threshold)-min(threshold)+1E-10)
        threshold = np.append(threshold,0)
        print('DF:', auc(fpr,tpr))
        print('ADP:', auc(threshold,tpr))
        print('JAD:', auc(fpr,tpr)+auc(threshold,tpr))
        print('OAD:', auc(threshold,tpr)+(1-auc(threshold,fpr)))
        print('BDP:', 1-auc(threshold,fpr))
        print('JBS:', auc(fpr,tpr)+(1-auc(threshold,fpr)))
        print('ADBS:', auc(threshold,tpr)-auc(threshold,fpr))
        print('SBPR:', auc(threshold,tpr)/(1-auc(threshold,fpr)))
        return fpr, tpr, threshold

    def plot_result(tensor, name, out_dir="./results"):
        os.makedirs(out_dir, exist_ok=True)
        img = tensor.cpu().detach().numpy()
        fig = plt.figure(figsize=(6, 6))
        plt.imshow(img, cmap="hot", interpolation="nearest")
        plt.axis("off")
        fig.savefig(os.path.join(out_dir, f"{name}.png"),bbox_inches="tight",pad_inches=0)
        plt.close(fig)
