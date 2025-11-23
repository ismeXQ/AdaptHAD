import torch
import os
import argparse
import re
from scipy.io import savemat
import modules.utils as utils
from modules.utils import Metrics
from modules.model import HADNet

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')



def get_arguments():
    parser = argparse.ArgumentParser(description='AdaptHAD')
    parser.add_argument('--data_dir', type=str, default='./datasets/')
    parser.add_argument('--pt_path', type=str, default='./checkpoints/')
    parser.add_argument('--save_path', type=str, default='./results/')
    parser.add_argument('--detec_patch_size', type=int, default=(16,16))
    args = parser.parse_args()
    return args



if __name__ == "__main__":
    args = get_arguments()
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    print("\nDetecting...")

    # Model paramters
    files = [f for f in os.listdir(args.pt_path) if f.startswith("model_layer") and f.endswith(".pt")]
    if len(files) == 0:
        raise FileNotFoundError("\nNo model_layer*.pt files were matched")
    filename = files[0]
    filepath = os.path.join(args.pt_path, filename)
    pattern = r"layer(\d+)_embdim(\d+)_head(\d+)_k(\d+)"
    m = re.search(pattern, filename)
    if not m:
        raise ValueError(f"\nThe filename format is incorrec: {filename}")
    args.layers = int(m.group(1))
    args.emb_dim = int(m.group(2))
    args.num_heads = int(m.group(3))
    args.k = int(m.group(4))

    # Load model
    model = HADNet(args.emb_dim, args.layers, args.num_heads, num_k=args.k).to(device)
    model.eval()
    model.load_state_dict(torch.load(filepath))

    # Dataset
    data_list = [
        {'data_name': 'HYDICE_Urban_80_100_174', 'sensor_name': 'HYDICE'},
        {'data_name': 'WHU_Hi_River_105_168_135', 'sensor_name': 'WHU'},
        {'data_name': 'SIM_GA_Scenario_375_450_511', 'sensor_name': 'SIM-GA'},
        {'data_name': 'Hyperion_Loukia_249_945_175', 'sensor_name': 'Hyperion'},
        {'data_name': 'Zhuhai_Ocean_1000_1000_32', 'sensor_name': 'Zhuhai-1'},
        ]

    # Detection
    for dict in data_list:
        data_name = dict['data_name']
        sensor_name = dict['sensor_name']
        print("\ndata_name:{}".format(data_name))
        data_path = os.path.join(args.data_dir, "{}.mat".format(data_name))

        data_patches, image_shape, input_map, gt = utils.data_loader(args,data_path,device)
        out_patches = utils.detec(model,data_patches)
        out_map = utils.merge_patches_2d(out_patches, image_shape)
        savemat(args.save_path + 'out_map_{}.mat'.format(sensor_name),{'out_map':out_map.cpu().detach().numpy()})

        Metrics.plot_result(out_map,name='out_map_{}'.format(sensor_name))
        fpr, tpr, threshold = Metrics.AUC_metrics(gt,out_map)

    print("====> The detection has finished. ")